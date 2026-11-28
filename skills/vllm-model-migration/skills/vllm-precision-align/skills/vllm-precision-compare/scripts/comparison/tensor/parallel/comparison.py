"""以逻辑分片身份配对双端原件，分 rank 保存覆盖、误差和可证实的 CPU 参考。"""
from collections import defaultdict
from itertools import product

from ..capture import READ_ERRORS, capture_call, missing
from ..metrics import metrics
from .. import oracle
from . import index, layout


def checked_pieces(call, slot, side, rank, rows, value, size, torch):
    layout.planned(slot, side, size)
    actual = rows[call['id'],slot['id']].get('logical_partition')
    if actual != slot['tp_layout'][side][rank]:
        raise ValueError('原生分片标识与该 rank 的逻辑映射不同')
    return layout.split(value, actual, torch)


def rank_call(call, side, capture, size, torch):
    _, members, total = capture
    values, order, sources = {}, {}, {}
    pieces = defaultdict(lambda: defaultdict(list))
    for rank, (bundle, rows, count) in members.items():
        prior_verified, prior_io = count['verified_slots'], count['calls_with_io']
        loaded, sources[rank], order[rank] = capture_call((bundle, rows, count), call, torch)
        count.update(verified_slots=prior_verified, calls_with_io=prior_io)
        values[rank] = {}
        for slot in call['slots']:
            key = slot['id']
            if key not in loaded:
                continue
            try:
                units = checked_pieces(call, slot, side, rank, rows, loaded[key], size, torch)
                for name, value in units:
                    pieces[key][name].append((rank, value))
                values[rank][key] = loaded[key]
                count['verified_slots'] += int(not loaded[key].scale_issue)
            except READ_ERRORS as error:
                missing(count, call['id'], key, error)
        roles = {slot['role'] for slot in call['slots'] if slot['id'] in values[rank]}
        count['calls_with_io'] += int({'input','output'} <= roles)
    return pieces, values, order, sources


def paired(slot, pieces, limits, torch, size):
    key = slot['id']
    base = {'slot':key, 'role':slot['role']}
    try:
        gpu, npu = [layout.planned(slot, side, size) for side in ('gpu','npu')]
        if gpu != npu:
            raise ValueError('双端映射的全局区间、head 或部分贡献不对应')
    except READ_ERRORS as error:
        return [{**base, 'result':'not_evaluated', 'reason':str(error)}]
    results = []
    for name in gpu:
        pairs = list(product(pieces['gpu'][key][name], pieces['npu'][key][name]))
        if not pairs:
            results.append({**base, 'partition':layout.describe(name), 'result':'not_evaluated', 'reason':'缺少双端可比的逻辑分片'})
        for (grank, left), (nrank, right) in pairs:
            try:
                result = metrics(right, left, limits, torch, device_pair=True, allow_inf=slot.get('allow_matching_inf',False))
            except READ_ERRORS as error:
                result = {'result':'not_evaluated','reason':str(error)}
            results.append({**base, 'partition':layout.describe(name), 'ranks':{'gpu':grank,'npu':nrank}, **result})
    return results


def cpu_pairs(call, values, limits, torch, plan):
    if not call.get('cpu_reference'):
        return {'result':'not_evaluated', 'reason':'该调用没有 CPU 定义'}
    checks = []
    for grank, gpu in values['gpu'].items():
        for nrank, npu in values['npu'].items():
            if not equivalent(call, gpu, npu, grank, nrank):
                continue
            check = oracle.compare(call, {'gpu':gpu,'npu':npu}, limits, torch, plan)
            checks.append({'ranks':{'gpu':grank, 'npu':nrank}, **check})
    expected = set(plan['ranks'])
    complete = all({row['ranks'][side] for row in checks} == expected for side in ('gpu','npu'))
    states = {check['result'] for check in checks}
    result = 'mismatch' if 'mismatch' in states else 'aligned' if complete and states == {'aligned'} else 'not_evaluated'
    return {'result':result, 'rank_pairs':checks, 'reason':None if complete else '缺少完整、等价的逐 rank CPU 运算边界'}


def local_operator(call, specs):
    if all(layout['kind'] == 'replicated' for layout in specs.values()):
        return True
    cpu = call['cpu_reference']
    if not isinstance(cpu, dict):
        return False
    if cpu.get('op') in ('add','mul','silu','gelu'):
        return True
    if cpu.get('op') != 'linear':
        return False
    # Column-parallel linear with an unsplit activation and corresponding output-channel weights.
    try:
        args = cpu['inputs']
        x, weight, out = specs[args['x']], specs[args['weight']], specs[cpu['output']]
        channel = lambda spec: {key:value for key,value in spec.items() if key != 'axis'}
        bias = specs[args['bias']] if 'bias' in args else weight
        return (x['kind'] == 'replicated' and weight.get('axis') == 0 and weight['kind'] != 'replicated'
                and channel(weight) == channel(out) == channel(bias))
    except (KeyError, TypeError):
        return False


def equivalent(call, gpu, npu, grank, nrank):
    specs = {}
    for slot in call['slots']:
        if slot['id'] not in gpu or slot['id'] not in npu:
            return False
        layouts = slot['tp_layout']
        specs[slot['id']] = layouts['gpu'][grank]
        if layouts['gpu'][grank] != layouts['npu'][nrank] or layouts['gpu'][grank]['kind'] == 'partial':
            return False
    return local_operator(call, specs)


def compare_call(call, sides, limits, torch, plan):
    size = len(plan['ranks'])
    pieces, values, orders, sources = {}, {}, {}, {}
    for side, capture in sides.items():
        pieces[side], values[side], observed, collected = rank_call(call, side, capture, size, torch)
        orders[side] = {str(rank): seq for rank, seq in observed.items()}
        sources[side] = {str(rank): rows for rank, rows in collected.items()}
    # Only a worker order proved equal across every participating rank orders whole calls.
    order = {side: next(iter(set(rows.values()))) if len(set(rows.values())) == 1 else None for side, rows in orders.items()}
    row = {'id':call['id'], 'kind':call['kind'], 'occurrence':call['occurrence'], 'execution_order':order,
           'rank_execution_order':orders, 'sources':sources, 'slots':[]}
    if len(sides) == 2:
        row['slots'] = [item for slot in call['slots'] for item in paired(slot, pieces, limits, torch, size)]
        row['cpu_check'] = cpu_pairs(call, values, limits, torch, plan)
        states = {item['result'] for item in row['slots']}
        row['result'] = 'fail' if 'fail' in states else 'pass' if states == {'pass'} else 'not_evaluated'
    return row


def evaluate(req, plan, limits, torch):
    expected = {(c['id'], s['id']) for c in plan.value['calls'] for s in c['slots']}
    sides = {side: index.open_side(req[side], side, plan, expected) for side in ('gpu','npu') if side in req}
    for side, (_, _, totals) in sides.items():
        for rank, count in totals['ranks'].items():
            count['expected_device'] = plan.value['topology'][side]['devices'][rank]
    calls = [compare_call(call, sides, limits, torch, plan.value) for call in plan.value['calls']]
    for capture in sides.values():
        index.consolidate(capture)
    return sides, calls
