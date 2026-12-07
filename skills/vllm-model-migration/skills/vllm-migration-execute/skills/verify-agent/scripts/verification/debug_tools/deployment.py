"""部署和独立 GPU 采集的依赖计划、只读挂载及准备回执。"""
from pathlib import Path
import sys

from ..evidence import sha256
from . import transport
from .environment.artifacts import MINDIE_VERSION, PROBE_VERSION


def npu_plan(request):
    capture = request.get('worker_capture', {})
    graph = capture.get('adapter') == 'msprobe_pytorch_aclgraph'
    return {'packages': {'mindstudio-probe': capture.get('expected_msprobe_version'),
                         'mindie-debugger': MINDIE_VERSION if capture.get('decode_cache') else None},
            'native': graph and capture.get('native_dump', True) is True,
            'graph_cache': graph and bool(capture.get('decode_cache')),
            'wheelhouse': request.get('debug_tool_install', {}).get('wheelhouse')}


def describe(request):
    plan = npu_plan(request)
    owned = request['service']['ownership'] == 'owned'
    return {**plan, 'operation': 'install_missing' if owned else 'read_only',
            'python': request['runtime']['python'], 'kind': request['runtime']['kind'],
            'missing_versions': {'mindstudio-probe': plan['packages']['mindstudio-probe'] or PROBE_VERSION,
                                 'mindie-debugger': MINDIE_VERSION},
            'source': 'wheelhouse' if plan['wheelhouse'] else 'upstream'}


def wheel_mount(request, nonce):
    options = request.get('debug_tool_install')
    if not options:
        return [], None
    source = Path(options['wheelhouse'])
    target = '/run/vllm-debug-wheels-' + nonce
    # 缺少现场介质时保留离线请求，由目标探针逐包报告缺项，普通服务仍可启动。
    try:
        available = source.is_dir() and (source / 'SHA256SUMS').is_file()
    except OSError:
        available = False
    if not available:
        return [], target
    return ['--mount', f'type=bind,src={source},dst={target},readonly'], target


def prepare(request, resource, folder, manifest):
    spec = npu_plan(request)
    spec['read_only'] = resource['ownership'] != 'owned'
    checks = manifest['detailed_report']['runtime_checks']
    spec['executable_realpath'] = checks['executable_realpath']
    if resource['kind'] == 'docker' and spec['wheelhouse'] and not spec['read_only']:
        spec['wheelhouse'] = resource['debug_wheelhouse']
    result = transport.service_run(request, resource, spec, folder)
    path = folder / 'debug-tool-preparation.json'
    manifest['detailed_report']['debug_tools'] = {'packages': {k: v['status'] for k, v in result['packages'].items()},
                                                  'receipt': {'path': str(path), 'sha256': sha256(path)}}
    if any(row.get('runtime_before') != row.get('runtime_after') for row in result['packages'].values()):
        raise ValueError('推理栈在调试包准备期间变化，需要重新核验运行环境')


def gpu_prepare(plan, wheelhouse, folder):
    if wheelhouse is not None:
        from migration_contracts.debug_tool_install import validate
        validate({'wheelhouse': str(wheelhouse)})
    spec = {'packages': {'mindstudio-probe': plan['runtime_versions']['gpu']['msprobe']},
            'native': False, 'wheelhouse': str(wheelhouse) if wheelhouse is not None else None}
    result = transport.local_run(sys.executable, spec, folder)
    row = result['packages']['mindstudio-probe']
    if row['status'] == 'failed':
        raise ValueError('GPU 定点张量采集依赖未就绪：' + row['reason'])
