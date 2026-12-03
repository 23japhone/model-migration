"""独立写算子记录与 CPU 实际读取的逐位置 BF16 历史。"""
from collections import defaultdict
import hashlib
from pathlib import Path

from ..evidence import bound, read
from . import l0
from .l0_data import DATA_ERRORS, load


def assemble(records, side, history, torch):
    rows = {}
    for record in records:
        positions = record['positions']
        tensor = load(record[side], torch).tensor
        if tensor.ndim != 3 or tensor.dtype != torch.bfloat16 or len(tensor) != len(positions):
            raise ValueError('写后张量形状、精度或长度不符')
        page = history['page_size']
        for number, slot, value in zip(positions, record['slots'], tensor, strict=True):
            if number < 0 or number in rows:
                raise ValueError(f'逻辑位置无效或重复 {number}')
            if slot != history['blocks'][number//page]*page + number%page:
                raise ValueError(f'写算子实收槽与入口页表不符，位置 {number}')
            rows[number] = value
    return rows


def byte_comparison(expected, rows, positions, torch):
    if len(expected) != len(positions) or expected.dtype != torch.bfloat16:
        raise ValueError('参考张量长度或精度不符')
    missing = [i for i in positions if i not in rows]
    if missing:
        raise ValueError(f'位置 {missing[0]} 缺少写后原值')
    stored = torch.stack([rows[i] for i in positions]) if positions else expected[:0]
    if stored.shape != expected.shape:
        raise ValueError('写后值与 CPU 使用的 K/V 形状不符')
    left, right = [t.contiguous().view(torch.uint8) for t in (stored, expected)]
    different = (left != right).flatten(1).any(dim=1).nonzero().flatten()
    first = positions[different[0].item()] if different.numel() else None
    return {'result':'pass' if first is None else 'fail', 'first_position':first,
            'positions_compared':len(positions), 'shape':list(expected.shape),'dtype':'bfloat16',
            'write_sha256':hashlib.sha256(left.numpy().tobytes()).hexdigest(),
            'reference_sha256':hashlib.sha256(right.numpy().tobytes()).hexdigest()}


def compare_side(side, expected, records, history, start, torch, *, current=None, positions=()):
    try:
        writes = assemble(records, side, history, torch)
        result = byte_comparison(load(expected, torch).tensor, writes, range(start), torch)
        if current is not None:
            if set(writes) != set(range(start + len(positions))):
                raise ValueError('写算子记录的完整位置集合与前文不同')
            current_tensor = load(current, torch).tensor.reshape(len(positions), *result['shape'][1:])
            result['current_write'] = byte_comparison(current_tensor, writes, positions, torch)
            if result['current_write']['result'] != 'pass':
                result['result'] = 'fail'
        return result
    except DATA_ERRORS as error:
        return {'result':'incomplete','reason':str(error)}


def comparisons(capture, torch):
    from .qwen3.graph import Replay
    from .l0_slots import frozen_policy
    limits = read(str(Path(__file__).resolve().parents[3]/'assets/tensor-tolerances.json')).value
    thresholds = frozen_policy({**limits,'basis':'per_tensor_dtype','floating_overrides':{}}, limits)
    graph = Replay(capture, 1, torch)
    results = {}
    gaps = list(capture['uncovered'])
    for group in l0.groups(capture, 1, gaps):
        selected = [(row, meta) for row, meta in group if row['module_type'].endswith(('.Qwen3Attention','.Attention'))]
        for result in l0.replay_group(selected, 1, thresholds, torch, graph):
            path = result['module_path']
            if path in results:
                gaps.append({'module_path':path,'reason':'同一目标前向包含多个 attention 调用'})
            else:
                results[path] = result
    return results, gaps


def layer_cache(layer, capture, grouped, rows, torch):
    try:
        inner, = rows[layer]
        history = inner['kv_prefix']
        if 'unavailable' in history:
            raise ValueError(history['unavailable'])
        positions = capture['positions']
        if not positions or history['positions'] != positions:
            raise ValueError('目标前向与历史记录位置不一致')
        args = inner['args']['items']
        sides = {side:compare_side(side, history[side], grouped[layer], history, positions[0], torch,
                                  current=args[index],positions=positions)
                 for index, side in enumerate(('key','value'),1)}
        return {**sides,'history_length':positions[0], 'page_size':history['page_size'],
                'history_pages':(positions[0]+history['page_size']-1)//history['page_size']}
    except DATA_ERRORS as error:
        return {'result':'incomplete','reason':str(error)}


def scope_gaps(capture, layers):
    if capture['phase'] == 'decode':
        if capture['positions'] != [len(capture['prefix_token_ids']) - 1]:
            return [{'reason':'decode 验收需要目标前向只处理当前 token'}]
        if any(row['cache'].get('history_pages',0) < 2 for row in layers):
            return [{'reason':'decode 验收需要每层真实历史跨至少两页'}]
    if capture['phase'] == 'prefill' and capture['positions'][0] != 0:
        return [{'reason':'首个输出的完整 prefill 必须从位置 0 开始'}]
    return []


def report(capture, torch):
    cpu, gaps = comparisons(capture, torch)
    rows, written = defaultdict(list), defaultdict(list)
    for row in capture['modules']:
        rows[row['module_path']].append(row)
    for rec in capture['writes']:
        if rec['internal_id'] != capture['internal_id'] or rec['rank'] != 0:
            gaps.append({'reason':'写入记录未绑定本次请求'})
            continue
        written[rec['layer']].append(rec)
    layers, statuses = [], []
    for i in range(40):
        outer = f'model.layers.{i}.self_attn'
        inner = outer+'.attn'
        cache = layer_cache(inner,capture,written,rows,torch)
        entry = {'layer':i,'cache':cache}
        statuses.extend(cache.get(k,{}).get('result','incomplete') for k in ('key','value'))
        for key, path in [('inner_attention',inner),('qwen3_attention',outer)]:
            entry[key] = cpu.get(path,{'result':'not_evaluated','reason':'缺少模块调用'})
            statuses.append(entry[key]['result'])
        layers.append(entry)
    gaps.extend(capture['write_errors'])
    gaps.extend(scope_gaps(capture,layers))
    complete = not gaps and all(s in ('pass','fail') for s in statuses)
    return {'layers':layers,'uncovered':gaps,'complete':complete,
            'result':'mismatch' if 'fail' in statuses else 'aligned' if complete else 'incomplete'}


def write_identity(record):
    return (record['layer'], tuple(record['positions']), tuple(record['slots']),
            record['key']['sha256'], record['value']['sha256'])


def verify_frames(capture):
    frames = {}
    errors = list(capture['write_errors'])
    for origin in capture['frames']:
        try:
            frame = bound(origin).value
            fid = frame['forward_id']
            if fid in frames or frame['internal_id'] != capture['internal_id'] or frame['rank'] != 0:
                raise ValueError('重复前向或请求身份不同')
            if frame['status'] != 'completed':
                raise ValueError('写缓存的前向未完成')
            frames[fid] = (frame['positions'], {write_identity(row) for row in frame.get('attention_writes', [])})
        except DATA_ERRORS as error:
            errors.append({'frame':origin, 'reason':str(error)})
    if frames.get(capture['forward_id'], (None, set()))[0] != capture['positions']:
        errors.append({'forward_id':capture['forward_id'], 'reason':'缺少位置一致的目标前向原件'})
    valid = []
    for record in capture['writes']:
        try:
            positions, original = frames[record['forward_id']]
            if positions != record['positions'] or write_identity(record) not in original:
                raise ValueError('写后记录与前向原件中的位置、写槽或 K/V 摘要不同')
            valid.append(record)
        except DATA_ERRORS as error:
            errors.append({'layer':record.get('layer'), 'reason':'写后记录未通过前向核对：' + str(error)})
    return {**capture,'writes':valid,'write_errors':errors}


def run(request, request_ref):
    import torch
    receipt = bound(request['receipt']).value
    capture = bound(receipt['tensor_bundle']).value
    plan = bound(receipt['plan']).value
    if (receipt['profile'] != 'tensor_alignment' or capture['format'] != 'qwen3-attention-replay-capture-v1'
            or capture['trace_id'] != receipt['trace_id'] or capture['plan_sha256'] != receipt['plan']['sha256']
            or capture['deployment'] != receipt['source'] or plan['deployment'] != receipt['source']):
        raise ValueError('专项采集包与租约、计划或部署不符')
    if any(capture[k] != plan[k] for k in ('position','phase','prompt_token_ids','prefix_token_ids',
                                            'topology','model_identity')):
        raise ValueError('目标步、模型或前文与封存计划不符')
    capture = verify_frames(capture)
    with torch.inference_mode():
        results = report(capture,torch)
    return {'format':'qwen3-attention-replay-report-v1','request':request_ref, **request,
            'capture':receipt['tensor_bundle'],'evidence_kind':capture['evidence_kind'],'forward_id':capture['forward_id'],
            'runtime_versions':capture['runtime_versions'],'topology':capture['topology'],
            'phase':capture['phase'],'positions':capture['positions'], **results}
