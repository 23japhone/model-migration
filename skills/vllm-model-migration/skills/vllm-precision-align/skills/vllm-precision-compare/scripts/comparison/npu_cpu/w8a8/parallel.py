"""Join W8A8 Dense local results using the sealed TP layout."""
from ..l0_data import DATA_ERRORS, load
from ..l0_slots import Missing, conclusion, slots
from . import replay


FORMAT = 'w8a8-tp-linear-v1'
KINDS = {'row', 'column', 'qkv', 'merged_column', 'replicated'}


def layout(row, size):
    value = row['w8a8'].get('tp') or {}
    if (value.get('format'), value.get('rank'), value.get('size')) != (FORMAT, row['rank'], size):
        raise ValueError('W8A8 多卡需要实际 TP 模块布局及 rank，旧 TP1 原件不可作为多卡参考')
    if value.get('kind') not in KINDS:
        raise ValueError('W8A8 TP 模块类型未适配')
    return value


def input_shard(original, tp):
    start, end = tp['input_partition']
    if start < 0 or end <= start or end > tp['input_size']:
        raise ValueError('W8A8 输入分片范围无效')
    if tp['kind'] == 'row':
        width = tp['input_size'] // tp['size']
        if tp['input_size'] % tp['size'] or (start, end) != (tp['rank']*width, (tp['rank']+1)*width):
            raise ValueError('W8A8 行并行输入分片与 rank 不符')
    elif (start, end) != (0, tp['input_size']):
        raise ValueError('W8A8 列并行或复制模块需要完整 K 维输入')
    local = tp['kind'] == 'row' and tp['input_is_parallel']
    width = end-start if local else tp['input_size']
    if original.ndim != 2 or original.shape[-1] != width:
        raise ValueError('W8A8 模块输入与 TP 布局不符')
    return original if local else original[:, start:end]


def communication(tp):
    if tp['kind'] == 'row' and tp['reduce_results']:
        return 'all_reduce'
    if tp['kind'] in ('column','qkv','merged_column') and tp['gather_output']:
        return 'all_gather'
    return None


def shard_ranges(segments, rank, size):
    offset = 0
    ranges = []
    for width, replicas in segments:
        if width <= 0 or replicas <= 0 or size % replicas:
            raise ValueError('W8A8 N 维分片或复制数与 TP 拓扑不符')
        local, rest = divmod(width, size//replicas)
        if rest:
            raise ValueError('W8A8 列并行逻辑段无法按 TP 等分')
        start = offset+rank//replicas*local
        ranges.append([start,start+local])
        offset += width
    return ranges, offset


def output_width(tp):
    partitions = tp['output_partition']
    kind = tp['kind']
    width = tp['output_size']
    if kind in ('row','replicated'):
        expected, logical = [[0,width]], width
    else:
        segments = [[width,1]] if kind == 'column' else tp['output_segments']
        expected, logical = shard_ranges(segments, tp['rank'], tp['size'])
    if width <= 0 or not partitions or (partitions,width) != (expected,logical):
        raise ValueError('W8A8 N 维输出分片与 rank 或逻辑段不符')
    return sum(end-start for start,end in partitions)


def module_bias(call, tp, torch):
    basis = tp['bias']
    bias = call['matmul']['bias']
    use_bias = basis is not None and not tp['skip_bias_add'] and (tp['kind'] != 'row' or tp['rank'] == 0)
    if use_bias:
        replay.checked_link(basis, bias, torch, 'TP bias')
    elif bias is not None:
        raise ValueError('W8A8 GEMM 在不应加入 bias 的 rank 使用了 bias')
    if tp['skip_bias_add'] and basis is not None:
        return load(basis, torch).tensor
    return None


def local(row, tp, thresholds, torch):
    if row['w8a8'].get('graph'):
        from .graph import evaluate
        reports, expected = evaluate(row,thresholds,torch,tp=tp)
        bias = module_bias(row['w8a8'],tp,torch) if expected is not None else None
        return [slot for api in reports for slot in api['slots']], expected, bias
    checks, expected = replay.operation_checks(row, thresholds, torch, tp=tp)
    if expected.shape[-1] != output_width(tp):
        raise ValueError('W8A8 GEMM 输出宽度与 N 维分片不符')
    bias = module_bias(row['w8a8'], tp, torch)
    return [slot for group in checks for slot in group], expected, bias


def read_peer(row, size, torch):
    tp = layout(row, size)
    call = row['w8a8']
    event = call.get('collective') or {}
    if call.get('issue') or call.get('collective_issue'):
        raise ValueError(call.get('issue') or call['collective_issue'])
    op = communication(tp)
    if op is None or event.get('operator') != op or event.get('members') != list(range(size)):
        raise ValueError('缺少同一标准 TP 组的 W8A8 通信输入或输出')
    if call.get('graph') and not event.get('group_name'):
        raise ValueError('W8A8 原图通信缺少实际 TP 组名称')
    value = replay.checked_link(call['matmul']['output'], event['input'], torch, 'TP 通信输入')
    if value.shape[-1] != output_width(tp):
        raise ValueError('W8A8 通信输入与本地 GEMM 布局不符')
    return tp, event, value


def aggregate(values, op, torch):
    if any(v.shape != values[0].shape or v.dtype != values[0].dtype for v in values):
        raise ValueError('W8A8 同组通信输入的形状或 dtype 不一致')
    if op == 'all_gather':
        return torch.cat(values, dim=-1)
    return torch.stack([value.double() for value in values]).sum(0).to(values[0].dtype)


def collective(rows, size, torch):
    peers = {row['rank']:row for row in rows}
    if len(peers) != len(rows) or peers.keys() != set(range(size)):
        raise ValueError('W8A8 通信参考缺少唯一的 TP 全员输入')
    parts = [read_peer(peers[rank], size, torch) for rank in range(size)]
    tp0, event0, _ = parts[0]
    op = event0['operator']
    key = (tp0['kind'],tp0['input_size'],tp0['output_size'],event0['index'],event0.get('group_name'))
    if any((tp['kind'],tp['input_size'],tp['output_size'],event['index'],event.get('group_name')) != key
           or event['operator'] != op
           for tp,event,_ in parts):
        raise ValueError('W8A8 TP 通信成员未执行同一次模块通信')
    origin = {(r['forward_id'],r['module_path'],r['occurrence'],r['w8a8']['mode']) for r in rows}
    if len(origin) != 1:
        raise ValueError('W8A8 通信成员来自不同前向、调用或配方')
    if op == 'all_gather' and tp0['kind'] != 'column':
        raise ValueError('打包投影的列收集尚缺实际拼接参考')
    return op, aggregate([value for _,_,value in parts], op, torch)


def collective_slots(row, expected, thresholds, torch):
    event = row['w8a8']['collective']
    return slots(event['output'], expected, ['w8a8','collective',event['operator']], thresholds, torch)


def missing(boundary, error):
    return {'slot':['w8a8',boundary], 'result':'not_evaluated', 'reason':str(error)}


def module_slots(row, value, bias, tp, thresholds, torch):
    expected = (value, bias) if tp['return_bias'] else value
    return slots(row['output'], expected, ['output'], thresholds, torch)


def checked_collective(rows_by_rank, size, torch):
    try:
        return collective(list(rows_by_rank.values()), size, torch), None
    except DATA_ERRORS as error:
        return None, str(error)


def result(row, meta, checks, boundaries):
    report = {**meta, 'result':conclusion(checks), 'basis':FORMAT, 'w8a8_mode':row['w8a8']['mode'],
              'failure_boundaries':sorted(boundaries), 'slots':checks}
    if any(slot['slot'][:2] == ['w8a8','fused_quantize'] for slot in checks):
        report['unobserved_intermediates'] = ['rms_norm_output']
    return report


def group(members, size, thresholds, torch):
    rows = [row for row,_ in members]
    actual, error = checked_collective({row['rank']:row for row in rows}, size, torch)
    local_rows = []
    expected = {}
    for row, meta in members:
        try:
            tp = layout(row, size)
            checks, value, bias = local(row, tp, thresholds, torch)
            local_rows.append((row, meta, tp, checks, value, bias))
            if value is not None:
                expected[meta['rank']] = value
        except DATA_ERRORS as cause:
            yield result(row, meta, [missing('local', cause)], set())
    joined = reference_aggregate(expected, size, actual, torch)
    for row, meta, tp, checks, value, bias in local_rows:
        try:
            yield finish(row, meta, tp, checks, value, bias, actual, error, joined, thresholds, torch)
        except DATA_ERRORS as cause:
            yield result(row, meta, [*checks, missing('output', cause)], set())


def reference_aggregate(expected, size, actual, torch):
    if actual is None or len(expected) != size:
        return None
    try:
        return aggregate([expected[rank] for rank in range(size)], actual[0], torch)
    except DATA_ERRORS as error:
        return Missing(str(error))


def finish(row, meta, tp, checks, value, bias, actual, error, joined, thresholds, torch):
    boundaries = {slot['slot'][1] for slot in checks if slot['result'] == 'fail'}
    if communication(tp):
        measured = collective_slots(row, actual[1], thresholds, torch) if actual else [missing('collective', error)]
        checks.extend(measured)
        if conclusion(measured) == 'fail':
            boundaries.add('collective')
        terminal = observed_terminal(row, thresholds, torch) if actual else []
    else:
        terminal = (module_slots(row, value, bias, tp, thresholds, torch) if value is not None
                    else [missing('module_output','本地 GEMM 参考不可用')])
    if conclusion(terminal) == 'fail':
        boundaries.add('module_output')
    report = result(row, meta, [*checks, *terminal], boundaries)
    if joined is not None:
        report['tp_module_reference'] = (slots(row['output'], joined, ['output'], thresholds, torch)
                                         if isinstance(joined, Missing)
                                         else module_slots(row, joined, bias, tp, thresholds, torch))
    return report


def observed_apis(row, size, thresholds, torch):
    try:
        tp = layout(row, size)
        if not row['w8a8'].get('graph'):
            module_bias(row['w8a8'],tp,torch)
        reports = replay.observed_apis(row, thresholds, torch, tp=tp)
    except DATA_ERRORS as error:
        reports = [api('W8A8 本地计算', 'local', [missing('local', error)])]
    if 'w8a8_collective_peers' in row:
        reports.extend(observed_collective(row, size, thresholds, torch))
    return reports


def observed_collective(row, size, thresholds, torch):
    peers = row['w8a8_collective_peers']
    try:
        if not any(peer['rank'] == row['rank'] and peer['input_sha256'] == row['input_sha256'] for peer in peers):
            raise ValueError('W8A8 通信选定 rank 未绑定失败调用输入')
        op, expected = collective(peers, size, torch)
    except DATA_ERRORS as error:
        return [api('TP collective', 'collective', [missing('collective', error)])]
    checks = [{**slot,'rank':peer['rank']} for peer in peers
              for slot in collective_slots(peer, expected, thresholds, torch)]
    terminal = [slot for peer in peers for slot in observed_terminal(peer, thresholds, torch)]
    sources = [{'rank':peer['rank'],**peer['w8a8']['collective']['execution']} for peer in peers
               if 'execution' in peer['w8a8']['collective']]
    distributed = api(op, 'collective', checks)
    if sources:
        distributed['rank_executions'] = sources
    return [distributed, api('TP module output', 'module_output', terminal)]


def observed_terminal(peer, thresholds, torch):
    call = peer['w8a8']
    tp = call['tp']
    try:
        bias = load(tp['bias'], torch).tensor if tp['skip_bias_add'] and tp['bias'] is not None else None
        out = load(call['collective']['output'], torch).tensor
        result = module_slots(peer, out, bias, tp, thresholds, torch)
    except DATA_ERRORS as error:
        result = [missing('module_output', error)]
    return [{**slot,'rank':peer['rank']} for slot in result]


def api(name, boundary, checks):
    status = {'pass':'pass','fail':'numeric_error','not_evaluated':'missing_evidence'}[conclusion(checks)]
    kind = {'collective':'distributed_api','module_output':'backend_boundary'}.get(boundary, 'npu_api')
    return {'api':name, 'kind':kind, 'boundary':boundary, 'basis':'observed_w8a8_cpu',
            'status':status, 'slots':checks}
