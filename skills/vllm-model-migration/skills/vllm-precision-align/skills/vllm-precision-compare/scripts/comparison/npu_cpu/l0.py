"""对同题、同前文的 L0 实物执行本地 CPU 模块前向，并定位需要 L1 的调用。"""
from collections import Counter, defaultdict
import re

from ..evidence import bound
from ..tensor.contract import check_members, natural
from . import l0_parallel
from .l0_replay import ModuleReplay
from .l0_data import DATA_ERRORS
from .l0_slots import Missing, frozen_policy, slots


TARGET = ('module_path', 'occurrence', 'rank', 'input_sha256')
SCOPE = ('case', 'phase', 'position', 'prefix_token_ids', 'model_identity')


def validated(request):
    from .binding import check_capture
    if set(request) != {'diagnostic_request', 'capture'}:
        raise ValueError('module-cpu 需要诊断请求和 L0 采集引用')
    ref = request['diagnostic_request']
    capture = bound(request['capture']).value
    diagnostic = check_capture(ref, capture, 'L0')
    if any(capture[k] != diagnostic[k] for k in SCOPE):
        raise ValueError('采集阶段、模型、样本或解码位置与诊断请求不匹配')
    topology = capture['topology']
    size = topology['tp_size']
    if not natural(size) or size < 1:
        raise ValueError('TP 成员数量无效')
    check_members(topology, size)
    prior = diagnostic['npu_replay'].get('topology')
    if prior is not None and any(prior[k] != topology[k] for k in ('tp_size', 'devices')):
        raise ValueError('L0 采集与目标请求的 TP 成员不符')
    if not all(isinstance(capture[key], list) for key in ('modules', 'uncovered')):
        raise ValueError('采集缺少模块或覆盖清单')
    spec = diagnostic['tensor_tolerances']
    check_reproduction(capture, diagnostic)
    return capture, size, frozen_policy(spec, bound(spec['source']).value)


def check_reproduction(capture, diagnostic):
    kind = capture['evidence_kind']
    if kind not in ('synthetic', 'runtime'):
        raise ValueError('未知 L0 采集证据类型')
    if kind == 'runtime':
        if not isinstance(capture.get('forward_id'), str) or not capture['forward_id']:
            raise ValueError('运行采集缺少目标前向标识')
        from .worker_evidence import reproduction, verified
        _, receipt = verified(capture)
        reproduction(capture, diagnostic)
        deployment = diagnostic['npu_replay'].get('diagnostic_capture_deployment') or diagnostic['npu_replay']['native_request']['measurement']['deployment']
        if capture['deployment'] != deployment:
            raise ValueError('L0 采集未绑定冻结的模型部署')
        origin = bound(deployment).value
        raw = origin['inputs']['source'] if origin.get('operation') == 'review' else deployment
        if receipt['source'] != raw:
            raise ValueError('L0 采集租约与实际部署不同')


def record(row, size):
    if not isinstance(row, dict):
        raise ValueError('无效模块调用记录')
    if not isinstance(row['module_path'], str) or not row['module_path'] or not natural(row['occurrence']):
        raise ValueError('缺少模块路径或调用序号')
    if not natural(row['rank']) or row['rank'] >= size or not natural(row['ordinal']):
        raise ValueError('模块 rank 或执行序号无效')
    if not isinstance(row['forward_id'], str) or not row['forward_id']:
        raise ValueError('缺少实际工作进程的前向身份')
    if not re.fullmatch('[0-9a-f]{64}', row['input_sha256']):
        raise ValueError('缺少实际模块输入摘要')
    return {k: row[k] for k in (*TARGET, 'ordinal', 'forward_id', 'module_type', 'execution') if k in row}


def groups(capture, size, gaps):
    grouped = defaultdict(list)
    fid = capture.get('forward_id')
    for index, row in enumerate(capture['modules']):
        try:
            meta = record(row, size)
            if fid is not None and meta['forward_id'] != fid:
                raise ValueError('模块调用未绑定本次工作进程的目标前向')
            grouped[meta['module_path'], meta['occurrence']].append((row, meta))
        except DATA_ERRORS as error:
            gaps.append({'index': index, 'reason': str(error)})
    for (path, occurrence), members in grouped.items():
        missing = set(range(size)) - {meta['rank'] for _, meta in members}
        gaps.extend({'module_path': path, 'occurrence': occurrence, 'rank': rank,
                     'reason': '该 TP rank 缺少对应的模块调用记录'} for rank in sorted(missing))
    return grouped.values()


def evaluated(row, meta, prediction, method, thresholds, torch):
    checks = slots(row['output'], prediction, ['output'], thresholds, torch)
    states = {slot['result'] for slot in checks}
    status = 'fail' if 'fail' in states else 'not_evaluated' if 'not_evaluated' in states else 'pass'
    source = method if isinstance(method, dict) else {'basis': method}
    return {**meta, 'result': status, **source, 'slots': checks}


def peer_results(pending, size, thresholds, torch):
    parts = {meta['rank']: local for row, meta, local in pending}
    joined = None
    if any(part.collective for part in parts.values()):
        try:
            joined = l0_parallel.collective(parts, size, torch)
        except DATA_ERRORS as error:
            joined = Missing(str(error))
    for row, meta, local in pending:
        reference = joined if local.collective else local.value
        if local.config['return_bias']:
            reference = (reference, local.bias)
        try:
            yield evaluated(row, meta, reference, 'verified_tp_cpu_equivalent', thresholds, torch)
        except DATA_ERRORS as error:
            yield {**meta, 'result': 'not_evaluated', 'reason': str(error), 'slots': []}


def replay_group(members, size, thresholds, torch, replay):
    ranks = Counter(meta['rank'] for _, meta in members)
    pending = []
    for row, meta in members:
        try:
            if ranks[meta['rank']] > 1:
                raise ValueError('同一 rank、模块及调用序号的实物重复')
            if torch is None:
                raise ValueError('当前 CPU 环境缺少 PyTorch')
            if row['reference_hint']['kind'] in (l0_parallel.COLUMN, l0_parallel.ROW, 'graph.linear'):
                pending.append((row, meta, l0_parallel.contribution(row, size, torch)))
                continue
            prediction, method = replay.forward(row)
            yield evaluated(row, meta, prediction, method, thresholds, torch)
        except DATA_ERRORS as error:
            yield {**meta, 'result': 'not_evaluated', 'reason': str(error), 'slots': []}
    yield from peer_results(pending, size, thresholds, torch)


def compare(capture, size, thresholds, torch):
    gaps = list(capture['uncovered'])
    modules, failed = [], []
    replay = ModuleReplay(capture, size, torch)
    for members in groups(capture, size, gaps):
        for result in replay_group(members, size, thresholds, torch, replay):
            target = {k: result[k] for k in TARGET}
            if result['result'] == 'fail':
                failed.append(target)
            if 'reason' in result:
                gaps.append({**target, 'reason': result['reason']})
            gaps.extend({**target, 'slot': check['slot'], 'reason': check['reason']} for check in result['slots']
                        if check['result'] == 'not_evaluated')
            modules.append(result)
    if not modules and not gaps:
        gaps.append({'reason': '未采集到可比较的模块调用'})
    return modules, failed, gaps


def run(request, request_ref):
    capture, size, thresholds = validated(request)
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None:
        modules, failed, gaps = compare(capture, size, thresholds, None)
    else:
        with torch.inference_mode():
            modules, failed, gaps = compare(capture, size, thresholds, torch)
    result = 'mismatch' if failed else 'insufficient_evidence' if gaps else 'aligned'
    coverage = {'observed_module_calls': len(capture['modules']),
                'compared_module_calls': sum(m['result'] in ('pass', 'fail') for m in modules),
                'compared_output_slots': sum(s['result'] in ('pass', 'fail') for m in modules for s in m['slots']),
                'uncovered_items': len(gaps)}
    return {'format': 'npu-cpu-module-report-v1', **request, 'evidence': {'request': request_ref}, 'coverage': coverage,
            **{k: capture[k] for k in SCOPE}, 'topology': capture['topology'], 'evidence_kind': capture['evidence_kind'],
            'modules': modules, 'failed_modules': failed, 'uncovered': gaps, 'result': result,
            'target_status': {'mismatch': 'fail', 'insufficient_evidence': 'not_evaluated', 'aligned': 'pass'}[result]}
