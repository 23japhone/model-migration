"""持有目标环境锁时重新探测分发包并按需安装，能力核验使用全新进程。"""
import fcntl
from importlib import metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import zipfile

from . import artifacts, resolver

CORE = ('torch', 'torch-npu', 'vllm', 'vllm-ascend')
PROBE_CHECK = 'from msprobe.pytorch import PrecisionDebugger\nassert callable(PrecisionDebugger)'
GRAPH_CHECK = ('from msprobe.pytorch import AclGraphDumper\nassert callable(AclGraphDumper)\n'
               'from msprobe.pytorch.aclgraph_dump import acl_tensor_save\nfrom msprobe.lib import aclgraph_dump_ext')
MINDIE_CHECK = ('from mindie_debugger.precision import MemoryWatchpoint\n'
                'assert all(callable(getattr(MemoryWatchpoint, n)) for n in ("watch", "check"))')


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def verify(name, spec):
    if name == artifacts.PROBE:
        checks = [PROBE_CHECK]
        if spec.get('native'):
            checks.append(GRAPH_CHECK)
    else:
        checks = [MINDIE_CHECK]
        if spec.get('graph_cache'):
            checks.append('from mindie_debugger.aclgraph import ACLGraphAddressTracker')
    clean = dict(os.environ, PYTHONOPTIMIZE='0')
    result = subprocess.run([sys.executable, '-B', '-c', '\n'.join(checks)], capture_output=True, text=True, env=clean)
    if result.returncode:
        raise ValueError('目标解释器接口复验失败：' + (result.stderr.strip().splitlines() or [''])[-1][:500])


def install_missing(row, name, spec, expected):
    if spec.get('read_only'):
        raise ValueError('已有服务缺少 ' + name)
    module = 'msprobe' if name == artifacts.PROBE else 'mindie_debugger'
    if util.find_spec(module) is not None:
        raise ValueError(f'{module} 可导入但缺少分发元数据，无法确认现有版本')
    if name == artifacts.MINDIE and sys.version_info < (3, 11):
        raise ValueError('mindie-debugger 0.1.4 需要 Python >=3.11')
    with TemporaryDirectory(prefix='vllm-debug-tool-') as temporary:
        folder = Path(temporary).resolve()
        path, origin = artifacts.acquire(folder, spec, name, expected)
        row.update(source=origin, wheel=path.name, sha256=artifacts.digest(path))
        if spec.get('native') and name == artifacts.PROBE:
            artifacts.require_native(path)
        row['installed_wheels'] = resolver.install(path, folder, spec.get('wheelhouse') is not None)


def ensure(row, name, spec):
    before = row['before']
    expected = spec['packages'][name]
    if before is None:
        expected = expected or (artifacts.PROBE_VERSION if name == artifacts.PROBE else artifacts.MINDIE_VERSION)
        install_missing(row, name, spec, expected)
    actual = version(name)
    if actual is None or (expected is not None and actual != expected):
        raise ValueError(f'{name} 版本不匹配，要求 {expected}，实际 {actual}')
    verify(name, spec)
    return 'reused' if before is not None else 'installed'


def prepare(spec, name):
    row = {'status': 'failed', 'python': sys.executable, 'prefix': sys.prefix}
    expected_python = spec.get('executable_realpath')
    if expected_python and str(Path(sys.executable).resolve()) != expected_python:
        return {**row, 'reason': '目标解释器与运行检查不同'}
    # 对 site-packages 目录 inode 加锁，隔离不同 venv，所有任务共享同一环境锁。
    fd = os.open(sysconfig.get_path('purelib'), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        row['before'] = version(name)
        row['runtime_before'] = {key: version(key) for key in CORE}
        try:
            row['status'] = ensure(row, name, spec)
        except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
            row['reason'] = str(error)
        row['after'] = version(name)
        row['runtime_after'] = {key: version(key) for key in CORE}
        if row['runtime_before'] != row['runtime_after']:
            row.update(status='failed', reason='安装前后推理栈版本变化')
    finally:
        os.close(fd)
    return row


if __name__ == '__main__':
    request = json.loads(sys.argv[1])
    print('DEBUG_TOOL_JSON=' + json.dumps(prepare(request, sys.argv[2])))
