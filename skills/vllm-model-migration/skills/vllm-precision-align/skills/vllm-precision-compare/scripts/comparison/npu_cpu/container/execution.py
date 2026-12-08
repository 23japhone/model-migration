"""仅凭阶段仍持有的本次采集凭据，在实际产出张量的 Docker 中执行 L0。"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

from ...evidence import bound, path_of
from .. import l0
from ..api import runtime
from . import transport


def active_capture(request):
    guidance = '请通过 precision.py --action tensor 重新采集并进行容器 CPU 复算'
    if not stat.S_ISFIFO(os.fstat(sys.stdin.fileno()).st_mode):
        raise ValueError(guidance)
    try:
        live = json.load(sys.stdin)
    except ValueError as exc:
        raise ValueError(guidance) from exc
    if not isinstance(live, dict) or not re.fullmatch('[a-f0-9]{64}', str(live.get('secret', ''))):
        raise ValueError(guidance)
    attempt = hashlib.sha256(live['secret'].encode('ascii')).hexdigest()
    from migration_contracts.l0_execution import measurement
    measurement(request.value, lambda ref: bound(ref).value, live['receipt'], attempt)
    return attempt, live['receipt']


def project(node, mounts):
    if isinstance(node, list):
        return [project(value, mounts) for value in node]
    if not isinstance(node, dict):
        return node
    if node.get('kind') == 'tensor':
        return {**node, 'path': transport.mapped(path_of(node['path']), mounts)}
    return {key: project(value, mounts) for key, value in node.items()}


def run(request, output):
    attempt, receipt = active_capture(request)
    capture, size, thresholds = l0.validated(request.value)
    _, handoff, raw = runtime.handoff_for(capture['deployment'])
    resource = handoff['resource']
    if resource['kind'] != 'docker':
        raise ValueError('本轮 L0 需要实际采集前向的 Docker 容器')
    runtime.verified_worker(capture, raw, handoff)
    prep = bound(handoff['worker_capture']['receipt']).value
    probe = prep['probe']
    identity = resource['identity']
    mounts = transport.inspect(identity)
    config = prep['config']
    if transport.mapped(Path(config['path']), mounts) != config['runtime_path']:
        raise ValueError('当前容器与采集准备时的挂载不一致')
    inputs = {key: capture[key] for key in (*l0.SCOPE, 'forward_id', 'topology', 'uncovered')}
    inputs['modules'] = project(capture['modules'], mounts)
    payload = {'capture': inputs, 'thresholds': thresholds, 'size': size,
               'python': probe['executable'], 'executable_realpath': probe['executable_realpath']}
    result = transport.compute(identity, handoff, payload, output.parent)
    if transport.inspect(identity) != mounts:
        raise ValueError('L0 复算期间实际容器挂载变化')
    execution = {**result.pop('worker'), 'kind': 'docker', 'identity': identity, 'attempt_id': attempt,
                 'capture_receipt': receipt, 'trace_id': capture['trace_id'], 'forward_id': capture['forward_id']}
    report = {**result, **request.value, 'execution': execution}
    from migration_contracts.l0_execution import verify
    verify(report, lambda ref: bound(ref).value, receipt)
    return report
