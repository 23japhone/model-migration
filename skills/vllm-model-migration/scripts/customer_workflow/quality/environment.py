"""质量复测的版本选择独立于普通测试，按需委托公开安装入口。"""
from pathlib import Path
import sys
import uuid

from coordination.runtime import sources
from coordination.runtime.process import call
from skill_paths import skill_root
from ..evaluation.routing import observation
from ..state import identity
from .resolution import publish


def prepare(request, root):
    work = root / 'installation' / uuid.uuid4().hex
    work.mkdir(parents=True)
    request_path = root / 'requests' / (identity(request) + '.json')
    publish(request_path, request)
    args = [sys.executable, '-B', str(skill_root('vllm-migration-prepare') / 'scripts/customer.py'),
            '--request', str(request_path), '--work-root', str(work), '--run-id', 'quality-environment']
    code, out = call(args, 7200, work, 'install')
    result = sources.parse(out)
    if code or result.get('status') != 'completed':
        raise ValueError('质量 EvalScope 独立环境准备失败：' + str(result.get('reason', work)))
    path = Path(result['manifest'])
    if path.resolve() != path or not path.is_relative_to(work):
        raise ValueError('环境准备返回的回执路径不属于本轮')
    reference = sources.ref(path)
    if sources.bound(reference)['inputs'] != request:
        raise ValueError('质量评测环境安装请求与回执不一致')
    return reference


def install_request(ordinary, context, version, root):
    request = {'operation': 'evalscope_environment', 'install': {'version': version}}
    if ordinary and 'runtime' not in ordinary and 'evalscope_container' not in context:
        request['install']['venv'] = str(root / 'environments' / ('evalscope-' + identity(version)[:16]))
    else:
        request['container'] = context.get('evalscope_container', {})
    return request


def environment(source, context, version, root):
    ordinary = context.get('evaluators', {}).get('evalscope', context.get('evaluator', {}))
    observed = source.get('evaluator_environment', ordinary)
    if ('runtime' in ordinary or 'evalscope_container' in context) and observed and 'runtime' not in observed:
        raise ValueError('质量评测缺少要求的容器运行环境')
    if observed.get('version') == version:
        return observed
    if 'evaluator_environment' in source:
        raise ValueError('基线显式绑定的评测环境版本不同')
    pin = root / 'environment-selection.json'
    if pin.exists():
        report = sources.bound(sources.read(pin))
    else:
        request = install_request(ordinary, context, version, root)
        ref = prepare(request, root)
        report = sources.bound(ref)
        publish(pin, ref)
    actual = report['result']
    if actual.get('versions', {}).get('evalscope') != version or report['status'] != 'completed':
        raise ValueError('评测安装回执与本次固定的 EvalScope 版本不符')
    if ('evalscope_container' in context or 'runtime' in ordinary) and 'runtime' not in actual:
        raise ValueError('已有质量准备回执没有绑定所需容器')
    if ('runtime' in actual) != ('container' in report['inputs']):
        raise ValueError('质量评测准备的运行环境与请求不符')
    return observation(actual, 'evalscope')
