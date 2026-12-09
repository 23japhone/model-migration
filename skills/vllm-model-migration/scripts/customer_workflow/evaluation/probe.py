"""仅观察已绑定 venv；绝不安装、重建、降级或寻找替代环境。"""
from pathlib import Path
import os
import shutil
import stat
import subprocess
import uuid

from evalscope_container import job
from coordination.runtime import sources
from coordination.runtime.evidence import EvidenceError, write

CODE = """import importlib.metadata as m,json,shutil,sys
from pathlib import Path
try:
    version = m.version("evalscope")
except m.PackageNotFoundError:
    version = None
value = {"python": sys.executable, "prefix": sys.prefix, "version": version}
if len(sys.argv) > 1:
    venv = Path(sys.argv[1])
    cli = venv / "bin/evalscope"
    value["paths_intact"] = (venv.resolve() == venv and cli.resolve() == cli and
                             shutil.which("evalscope", path=str(cli.parent)) == str(cli))
print(json.dumps(value))
"""

# 用镜像内已选基础 Python 区分文件缺失、权限错误和 Docker 启动失败。
IN_IMAGE = """import os,stat,sys
target,code,venv = sys.argv[1:]
try:
    regular = stat.S_ISREG(os.stat(target).st_mode)
except FileNotFoundError:
    regular = False
if regular:
    os.execv(target, [target, '-B', '-c', code, venv])
print('{"missing_python":true}')
"""


class Changed(ValueError):
    """有实际证据确认绑定环境已变化。"""


def logs(folder, argv, result=None, error=None):
    for name in ('stdout', 'stderr'):
        value = getattr(result or error, name, '') or ''
        if isinstance(value, bytes):
            value = value.decode('utf-8', errors='replace')
        write(folder / ('environment-probe.' + name + '.log'), value)
    write(folder / 'environment-probe.process.json', {
        'argv': argv, 'returncode': getattr(result, 'returncode', None), 'timeout_seconds': 30,
        'timed_out': isinstance(error, subprocess.TimeoutExpired), 'cancelled': isinstance(error, KeyboardInterrupt),
        'error': type(error).__name__ + ': ' + str(error) if error else None})


def host_python(binding, venv, folder, argv):
    try:
        if Path(venv).resolve() != Path(venv):
            raise Changed('绑定 venv 路径被重定向')
        mode = Path(binding['python']).stat().st_mode
    except FileNotFoundError as error:
        logs(folder, argv, error=error)
        raise Changed('绑定 Python 已消失') from error
    except (OSError, Changed) as error:
        logs(folder, argv, error=error)
        raise
    if not stat.S_ISREG(mode):
        logs(folder, argv, error=ValueError('绑定 Python 不再是普通文件'))
        raise Changed('绑定 Python 不再是普通文件')


def inspect(session, binding, venv, base_python):
    folder = session.attempt / 'environment-probes' / uuid.uuid4().hex
    try:
        folder.mkdir(parents=True)
    except OSError as error:
        raise EvidenceError('只读环境探测证据目录不可写') from error
    argv = [binding['python'], '-B', '-c', CODE]
    runtime = binding.get('runtime')
    if runtime is None:
        host_python(binding, venv, folder, argv)
    else:
        argv = [base_python, '-I', '-c', IN_IMAGE, binding['python'], CODE, venv]
    with job(runtime, argv) as command:
        result = execute(folder, command)
    if result.returncode:
        raise ValueError('无法核验绑定环境，详见只读探测证据')
    value = sources.parse(result.stdout)
    if runtime is not None:
        if value == {'missing_python': True} or value.get('paths_intact') is False:
            raise Changed('镜像中的绑定 Python、venv 路径或 EvalScope CLI 已变化')
        if value.pop('paths_intact', None) is not True:
            raise ValueError('容器探测缺少路径状态，未确认环境变化')
    return value


def execute(folder, argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, encoding='utf-8', errors='replace',
                                timeout=30, cwd=folder)
    except subprocess.TimeoutExpired as error:
        logs(folder, argv, error=error)
        raise ValueError('绑定环境只读探测超过 30 秒，未确认环境变化') from error
    except (OSError, KeyboardInterrupt) as error:
        logs(folder, argv, error=error)
        raise
    logs(folder, argv, result=result)
    return result


def check(session, options, binding):
    value = inspect(session, binding, options['venv'], options.get('python', 'python3'))
    if (set(value) != {'python', 'prefix', 'version'}
            or not all(isinstance(value.get(key), str) and value[key] for key in ('python', 'prefix'))
            or value['version'] is not None and (not isinstance(value['version'], str) or not value['version'].strip())):
        raise ValueError('只读环境探测结果不完整；未确认环境变化')
    if (value['python'] != binding['python'] or value['prefix'] != options['venv']
            or value['version'] != binding['version']):
        raise Changed('实际 Python、venv 归属或 EvalScope 版本已变化')


def cli(result, options, binding):
    path = Path(result['evalscope_executable'])
    if (result.get('runtime') != binding.get('runtime') or path.name not in ('evalscope', 'evalscope.exe')
            or path.parent != Path(binding['python']).parent or result['venv'] != options['venv']
            or result['python'] != binding['python'] or result['versions']['evalscope'] != binding['version']):
        raise ValueError('EvalScope 回执与环境绑定不同')
    if 'runtime' in binding:
        if path.name != 'evalscope':
            raise ValueError('容器 EvalScope CLI 路径与已探测位置不同')
        return
    if (shutil.which('evalscope', path=str(path.parent)) != str(path)
            or path != path.resolve() or not os.access(path, os.X_OK)):
        raise ValueError('EvalScope 可执行文件或环境绑定已变化')
