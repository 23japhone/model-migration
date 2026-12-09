"""Run independent W8A8 L1 math in the capture container."""
from ...evidence import bound, path_of
from .. import worker_evidence
from ..api import runtime
from ..l0_slots import frozen_policy
from . import transport
from .execution import project


def observed(row, capture, diagnostic, folder):
    if row['forward_id'] != capture['forward_id'] or row['w8a8']['mode'] != diagnostic['model'].get('w8a8_mode'):
        raise ValueError('W8A8 API 对照与实际目标前向或冻结配方不符')
    _, handoff, raw = runtime.handoff_for(capture['deployment'])
    if handoff['resource']['kind'] != 'docker':
        raise ValueError('W8A8 API 对照需要实际采集容器')
    runtime.verified_worker(capture, raw, handoff)
    worker_evidence.reproduction(capture, diagnostic)
    prep = bound(handoff['worker_capture']['receipt']).value
    spec = diagnostic['tensor_tolerances']
    thresholds = frozen_policy(spec, bound(spec['source']).value)
    identity = handoff['resource']['identity']
    mounts = transport.inspect(identity)
    config, probe = prep['config'], prep['probe']
    if transport.mapped(path_of(config['path']), mounts) != config['runtime_path']:
        raise ValueError('W8A8 采集容器的挂载发生变化')
    payload = {'w8a8_row':project(row, mounts), 'thresholds':thresholds, 'size':capture['topology']['tp_size'],
               'python':probe['executable'], 'executable_realpath':probe['executable_realpath']}
    result = transport.compute(identity, handoff, payload, folder)
    if transport.inspect(identity) != mounts:
        raise ValueError('W8A8 API 对照期间的容器挂载发生变化')
    if result['worker']['torch_version'] != capture['runtime_versions']['torch']:
        raise ValueError('W8A8 API 对照与采集使用的 PyTorch 版本不同')
    return result['apis'], {**result['worker'], 'identity':identity, 'forward_id':capture['forward_id']}
