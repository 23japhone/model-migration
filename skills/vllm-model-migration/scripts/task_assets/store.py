"""同一客户任务的本机证据目录；发布成功后才允许下次读取。"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile


ENV = 'VLLM_MIGRATION_TASK_ASSETS'
preview_records = ContextVar('preview_records', default=None)


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=1)
def boot():
    try:
        if platform.system() == 'Linux':
            return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        if platform.system() == 'Darwin':
            return subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.bootsessionuuid'], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


@contextmanager
def scope(parent, task, *, preview=False):
    pending = {} if preview else None
    token = preview_records.set(pending)
    old = os.environ.pop(ENV, None)
    try:
        identity = boot()
        if identity:
            path = Path(parent) / 'asset-cache-v1' / key([task, platform.node(), identity])
            if path != path.resolve():
                raise ValueError('资产缓存路径发生重定向')
            if not preview:
                path.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.environ[ENV] = str(path)
        yield pending
    finally:
        preview_records.reset(token)
        os.environ.pop(ENV, None)
        if old is not None:
            os.environ[ENV] = old


def directory():
    value = os.environ.get(ENV)
    if value:
        path = Path(value)
        if path == path.resolve() and (preview_records.get() is not None or path.is_dir()):
            return path
    return None


def location(category, identity):
    root = directory()
    if root is not None:
        return root / (category + '-' + key(identity))


def load(path):
    pending = preview_records.get()
    if pending and path in pending:
        return pending[path]
    if path is None or not path.is_file() or path.is_symlink():
        return None
    try:
        envelope = json.loads(path.read_bytes())
        if envelope['digest'] == key(envelope['value']):
            return envelope['value']
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save(path, value):
    if path is None:
        return
    pending = preview_records.get()
    if pending is not None:
        pending[path] = value
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w') as stream:
        name = stream.name
        try:
            json.dump({'digest': key(value), 'value': value}, stream)
            stream.flush()
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


@contextmanager
def exclusive(path):
    """同一缓存项只允许一个发布者，进程结束时释放文件锁。"""
    import fcntl
    with path.with_suffix('.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def publish(records):
    root = directory()
    for path, value in records.items():
        if path.parent == root:
            save(path, value)
