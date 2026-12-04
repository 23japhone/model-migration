"""封存专项的目标步以及同一请求中逐次写入的独立实物。"""
from ....evidence import write_json, read_bound
from ..adapters.state import read
from ..generation.tensor_alignment import target_prediction
from ..session_receipt import completed_forwards
from ..tensors import file_ref
from .seal import locate, rank_rows


def require_worker(ready):
    pid = ready.get('pid')
    capability = ready.get('attention_replay', {})
    if ready.get('rank_workers') or not ready.get('tensor_alignment'):
        raise ValueError(f'worker {pid} 缺少单卡同步 L0 采集能力')
    if capability.get('status') != 'ready':
        reason = capability.get('reason', '缺少 attention_replay 能力回执，请加载新版采集适配器')
        raise ValueError(f'worker {pid} 无法观测 KV 写入：{reason}')
    return capability


def verify_plan(plan, request, ready):
    require_worker(ready)
    if ready.get('rank_workers') or 'attention_replay/watch.py' not in ready.get('adapter_files', {}):
        raise ValueError('专项需要加载写缓存观察器的单卡 worker')
    if plan['deployment'] != read_bound(request['source'])['source']:
        raise ValueError('专项计划与本次部署不同')
    _, = plan['topology']['npu']['devices']


def writes(folder, paths, internal, plan):
    records, errors, frames = [], [], []
    for path in sorted(p for p in paths if p.name.startswith('end-')):
        frame = read(path)
        fid = frame['forward_id']
        if frame['internal_id'] != internal or path.name != 'end-'+fid+'.json' or frame.get('rank') != 0:
            raise ValueError('写后记录来自其他请求、前向或 rank')
        if frame['output_index'] >= plan['position']:
            continue
        indices = frame['positions']
        if [plan['prefix_token_ids'][i] for i in indices] != frame['input_ids']:
            raise ValueError('历史写入前向与本次冻结的 token 序列不同')
        frames.append(file_ref(path, folder))
        errors.extend(frame.get('attention_write_errors', []))
        if 'attention_writes' not in frame:
            errors.append({'forward_id':fid,'reason':'写算子观察器未启动'})
        for item in frame.get('attention_writes', []):
            try:
                if item['positions'] != frame['positions']:
                    raise ValueError('写入位置与实际前向输入不同')
                record = locate(item, folder/('writes-'+fid))
                records.append({**record, 'forward_id':fid, 'rank':0, 'internal_id':internal})
            except (OSError, KeyError, ValueError, TypeError) as error:
                errors.append({'layer':item.get('layer'), 'forward_id':fid,'reason':str(error)})
    return records, errors, frames


def seal(folder, intent, ready, mapped, tokens, plan):
    paths = completed_forwards(folder)
    digest = intent['tensor_plan']['sha256']
    marker = read(folder/'target-frame.json')
    if marker['plan_sha256'] != digest:
        raise ValueError('目标前向未绑定专项计划')
    idx = plan['position']-1
    versions = read(folder/f'prediction-{idx}.json')['versions']
    checked = {**plan, 'runtime_versions':{'npu':versions}}
    frame, _ = target_prediction(folder, mapped, tokens, checked, ready['vocab_size'],
                                 protocol=ready.get('capture_protocol',1))
    if (frame['forward_id'] != marker['forward_id'] or frame['device'] != str(ready['physical_id'])
            or frame['device'] != plan['topology']['npu']['devices'][0]):
        raise ValueError('目标前向或物理设备不符')
    modules, gaps = rank_rows(folder, frame, None, plan)
    snapshots, errors, frames = writes(folder, paths, mapped['internal_id'], plan)
    keys = ('deployment','model_identity','phase','position','prompt_token_ids','prefix_token_ids','topology')
    result = {k:plan[k] for k in keys}
    path = folder/'attention-replay.json'
    write_json(path, {**result,'format':'qwen3-attention-replay-capture-v1','evidence_kind':'runtime',
                      'plan_sha256':digest,'internal_id':mapped['internal_id'],'trace_id':intent['trace_id'],
                      'forward_id':frame['forward_id'],'positions':frame['positions'],'accepted_token_ids':tokens,
                      'modules':modules,'uncovered':gaps,'runtime_versions':{**versions,**frame.get('attention_platform',{})},
                      'writes':snapshots,'write_errors':errors,'frames':frames})
    return path
