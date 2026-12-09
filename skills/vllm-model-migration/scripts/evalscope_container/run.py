"""构造 CPU Docker 命令，只回收本次评测容器。"""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from . import mounts


def validate(value):
    if not isinstance(value, dict) or set(value) != {'kind', 'image_id', 'platform'}:
        raise ValueError('EvalScope 容器身份字段无效')
    if value['kind'] != 'docker' or not re.fullmatch('sha256:[0-9a-f]{64}', str(value['image_id'])):
        raise ValueError('EvalScope 容器必须绑定不可变 Docker image ID')
    if not re.fullmatch('linux/(arm64|amd64)(/v[0-9]+)?', str(value['platform'])):
        raise ValueError('EvalScope 容器平台无效')
    return dict(value)


def environment(env):
    allowed = {'PATH', 'PYTHONDONTWRITEBYTECODE', 'HF_HOME', 'HF_HUB_CACHE', 'HF_DATASETS_CACHE',
               'HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY', 'MODELSCOPE_CACHE',
               'VLLM_MIGRATION_TASK_ASSETS', 'TMPDIR', 'XDG_CACHE_HOME', 'TOKENIZERS_PARALLELISM', 'TRANSFORMERS_CACHE'}
    overrides = {key: value for key, value in (env or {}).items() if key in allowed}
    # Linux UID 不一定存在于镜像 passwd；库的临时文件均可在自有容器内创建。
    values = {'HOME': '/tmp', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', **overrides}
    return [arg for name, val in values.items() for arg in ('--env', name + '=' + val)]


def launch_args(runtime, argv, *, read=(), write=(), cwd=None, env=None):
    if runtime is None:
        return list(argv)
    identity = validate(runtime)
    supplementary = sorted(set(os.getgroups()) - {os.getgid()})
    groups = [arg for gid in supplementary for arg in ('--group-add', str(gid))]
    options = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=host',
               '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user', f'{os.getuid()}:{os.getgid()}',
               *groups, '--platform', identity['platform'], *environment(env), *mounts.arguments(read, write, cwd, argv[0])]
    if cwd is not None:
        options.extend(['--workdir', str(cwd)])
    return [*options, '--entrypoint', str(argv[0]), identity['image_id'], *map(str, argv[1:])]


def cleanup(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode and 'No such container' not in result.stderr:
        raise RuntimeError('EvalScope 容器回收失败：' + result.stderr.strip())
    return result.stdout.strip()


def remove_owned(cidfile, label, interrupted):
    if cidfile.is_file():
        cid = cidfile.read_text().strip()
    elif interrupted:
        # 取消可能早于 Docker CLI 写入 cidfile；仅按本次随机所有权标签查找。
        cid = cleanup(['docker', 'ps', '-aq', '--no-trunc', '--filter', 'label=' + label])
    else:
        return
    if cid:
        if not re.fullmatch('[0-9a-f]{64}', cid):
            raise RuntimeError('EvalScope 容器回收未取得唯一完整 ID')
        cleanup(['docker', 'rm', '--force', cid])


@contextmanager
def job(runtime, argv, *, read=(), write=(), cwd=None, env=None):
    cmd = launch_args(runtime, argv, read=read, write=write, cwd=cwd, env=env)
    if runtime is None:
        yield cmd
        return
    with tempfile.TemporaryDirectory(prefix='evalscope-job-') as private:
        cidfile = Path(private) / 'container.id'
        label = 'org.vllm-migration.evalscope-job=' + uuid.uuid4().hex
        try:
            yield [*cmd[:2], '--cidfile', str(cidfile), '--label', label, *cmd[2:]]
        except BaseException as error:
            if isinstance(error, FileNotFoundError) and error.filename == 'docker':
                raise
            try:
                remove_owned(cidfile, label, True)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as removal:
                message = f'{error}；无法确认本次评测容器已回收：{removal}'
                if isinstance(error, KeyboardInterrupt):
                    raise KeyboardInterrupt(message) from error
                raise RuntimeError(message) from error
            raise
        else:
            remove_owned(cidfile, label, False)
