"""同一主机启动、任务、文件状态上的流式摘要复用。"""
import hashlib
import os
from pathlib import Path
import stat

from .store import exclusive, location, load, preview_records, save, scope


def stamp(info):
    return [info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def identity(path):
    target = path.stat()
    if not stat.S_ISREG(target.st_mode):
        raise ValueError('资产须为普通文件')
    return [str(path.resolve()), stamp(path.lstat()), stamp(target)]


def read_digest(path, state, git):
    size = state[-1][3]
    sha = hashlib.sha256()
    blob = hashlib.sha1(f'blob {size}\0'.encode(), usedforsecurity=False) if git else None
    count = 0
    with path.open('rb') as stream:
        if stamp(os.fstat(stream.fileno())) != state[-1]:
            raise ValueError('打开资产时身份已变化')
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(data)
            if blob is not None:
                blob.update(data)
            count += len(data)
        if count != size or stamp(os.fstat(stream.fileno())) != state[-1]:
            raise ValueError('读取资产期间内容发生变化')
    value = {'size': size, 'sha256': sha.hexdigest()}
    if blob is not None:
        value['git_blob_sha1'] = blob.hexdigest()
    return value


def record(path, git=False):
    path = Path(path).absolute()
    state = identity(path)
    entry = location('file', str(path))
    if entry is None:
        return calculate(path, state, git)
    cached = matching(entry, state, git)
    if cached is not None:
        return cached
    pending = preview_records.get()
    if pending is not None:
        result = calculate(path, state, git)
        pending[entry] = {'state': state, 'record': result}
        return result
    with exclusive(entry):
        state = identity(path)
        cached = matching(entry, state, git)
        if cached is not None:
            return cached
        result = calculate(path, state, git)
        save(entry, {'state': state, 'record': result})
        return result


def matching(entry, state, git):
    saved = load(entry)
    if not isinstance(saved, dict) or saved.get('state') != state:
        return None
    result = saved.get('record', {})
    if 'sha256' in result and 'size' in result and (not git or 'git_blob_sha1' in result):
        return result


def calculate(path, state, git):
    result = read_digest(path, state, git)
    if identity(path) != state:
        raise ValueError('计算摘要期间资产路径或内容发生变化')
    return result


def sha256(path):
    return record(path)['sha256']
