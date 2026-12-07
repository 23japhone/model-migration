"""为每个参与目标前向的 TP worker 单独封存原始张量，并在请求目录索引。"""
from ....evidence import write_json
from ..adapters.state import read
from ..generation import tensor_alignment as tensors
from .precision import qualify_prediction, relative_ref, timeline, topology, verify_vector_files


def common_fields(plan, intent, ready, target):
    case = {k: plan[k] for k in ('case','position','prompt_token_ids','prefix_token_ids','model_identity')}
    return {**case, 'forward_id': target['forward_id'], 'hardware':'npu', 'evidence_kind':'runtime',
            'phase':target['phase'], 'plan_sha256':intent['tensor_plan']['sha256'],
            'trace_id':intent['trace_id'], 'world_size':len(ready['rank_workers'])}


def target_frame(directory, fid, common, versions, member, prediction):
    marker = read(directory / 'target-frame.json')
    if marker.get('forward_id') != fid or marker.get('plan_sha256') != common['plan_sha256']:
        raise ValueError(f'{directory.name} 的命中前向或计划不同')
    end = read(directory / ('end-' + fid + '.json'))
    if (end.get('targeted') is not True or end.get('versions') != versions
            or end.get('rank') != member['rank'] or end.get('output_index') != common['position'] - 1):
        raise ValueError(f'{directory.name} 的目标前向、rank、软件版本或位置不同')
    if prediction is None:
        return end, directory / ('end-' + fid + '.json')
    frame = read(directory / (fid + '.json'))
    mode_fields = ('graph_mode','replays','replay_errors') if member.get('mode')=='aclgraph' else ('native_step',)
    for key in ('dispatch','forward_id','rank','internal_id','positions','input_ids','logits_indices',
                'output_index','versions','tensors','tensor_errors','targeted',*mode_fields):
        if frame[key] != end[key]:
            raise ValueError('输出 rank 实际采样帧与目标前向结束帧不符')
    return frame, directory / (fid + '.json')


def seal_rank(folder, plan, common, member, prediction):
    rank = member['rank']
    directory = folder / f'rank{rank}'
    fid = common['forward_id']
    frame, origin = target_frame(directory, fid, common, plan['runtime_versions']['npu'], member, prediction)
    rows, missing = tensors.audit(directory, plan, frame)
    tensors.audit_payload_files(directory, frame, prediction, request_folder=folder, rank=rank)
    slots = {(call['id'], slot['id']): slot for call in plan['calls'] for slot in call['slots']}
    for row in rows:
        planned = slots[row['call'],row['slot']]['tp_layout']['npu'][rank]
        if row.get('logical_partition') != planned:
            raise ValueError(f'rank{rank} 记录的逻辑切片与计划不同')
    status = 'incomplete' if missing or frame['tensor_errors'] else 'completed'
    child = {**common, 'format':'tensor-bundle-v1', 'rank':rank, 'status':status,
             'tensors':rows, 'missing':missing, 'errors':frame['tensor_errors'],
             'capture_seconds':frame.get('capture_seconds'),
             'tensor_bytes':sum((directory / row['path']).stat().st_size for row in rows)}
    if prediction is not None:
        child['prediction'] = prediction
        child['prediction_bytes'] = sum((directory / prediction[k]['path']).stat().st_size
                                        for k in ('raw_logits','processed_probs'))
    child['native_index'] = tensors.native_index(directory, child, frame, member, origin=origin)
    path = directory / 'tensor-bundle.json'
    write_json(path, child)
    return {'rank':rank, 'forward_id':fid, 'package':relative_ref(path, folder)}, status


def verify_payload_scope(folder, ready):
    ranks = {folder / f"rank{member['rank']}" for member in ready['rank_workers']}
    suffixes = {'.pt','.npy','.npz','.pth','.part','.safetensors'}
    if any(p.suffix in suffixes and p.parent not in ranks for p in folder.rglob('*')):
        raise ValueError('定点采集在 rank 清单目录外保存了张量')


def seal_bundle(folder, intent, ready, mapped, tokens, plan):
    verify_payload_scope(folder, ready)
    entries = timeline(folder, intent, ready, mapped, tokens, target_index=plan['position'] - 1)
    target, = [e for e, _ in entries if e['output_index'] == plan['position'] - 1]
    fid = target['forward_id']
    out = ready['output_rank']
    directory = folder / f'rank{out}'
    actual, prediction = tensors.target_prediction(directory, mapped, tokens, plan, ready['vocab_size'],
                                                    request_folder=folder, protocol=ready.get('capture_protocol', 1))
    if actual['forward_id'] != fid:
        raise ValueError('目标预测行与实测调度前向不同')
    refs = [prediction[k] for k in ('raw_logits','processed_probs')]
    verify_vector_files(folder, directory, refs)
    common = common_fields(plan, intent, ready, target)
    packages, statuses = [], []
    for member in ready['rank_workers']:
        row, status = seal_rank(folder, plan, common, member, prediction if member['rank'] == out else None)
        packages.append(row)
        statuses.append(status)
    global_prediction = {k:qualify_prediction(prediction[k], directory) for k in ('raw_logits','processed_probs')}
    global_prediction['token_id'] = prediction['token_id']
    status = 'completed' if all(s == 'completed' for s in statuses) else 'incomplete'
    data = {**common, 'format':'tensor-capture-package-v2','output_rank':out,'status':status,
            'ranks':packages, 'topology':topology(ready), 'prediction':global_prediction,
            'accepted':relative_ref(folder / f"accepted-{target['output_index']}.json", folder),
            'dispatch':relative_ref(folder / f"dispatch-{target['ordinal']}.json", folder),
            'workers':[relative_ref(folder / f'member-rank{r}.json', folder) for r in range(len(packages))]}
    path = folder / 'tensor-bundle.json'
    write_json(path, data)
    return path, status
