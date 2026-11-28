"""用封存 NPU 原件构造显式 synthetic 的 GPU TP 包，供离线验收使用。"""
import argparse
import hashlib
import json
from pathlib import Path
from copy import deepcopy
import re
import shutil

import torch


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else stream_hash(stream)


def stream_hash(stream):
    checksum = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b''):
        checksum.update(chunk)
    return checksum.hexdigest()


def write(path, data, relative_to=None):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    return {'path':str(path.relative_to(relative_to) if relative_to else path), 'sha256':digest(path)}


def checked(root, ref):
    name = Path(ref['path'])
    path = root / name if root else name
    if root and (name.is_absolute() or '..' in name.parts):
        raise ValueError('引用必须位于原始包目录内')
    if path.resolve() != path or digest(path) != ref['sha256']:
        raise ValueError('文件路径或摘要不匹配：' + str(path))
    return path


def read(path):
    return json.loads(path.read_bytes())


def global_prediction(plan, output):
    record_path = checked(None, plan['predictions']['gpu'])
    record = read(record_path)
    pos = plan['position']-1
    prediction = {'token_id':record['output_token_ids'][pos]}
    for key in ('raw_logits','processed_probs'):
        value = record[key][pos]
        if isinstance(value, dict):
            src = checked(record_path.parent, value)
            dest = output / (key+'.bin')
            shutil.copyfile(src, dest)
            value = {**value, 'path':dest.name}
        prediction[key] = value
    return prediction


def source_members(path, plan, checksum):
    index = read(path)
    if index.get('format') != 'tensor-capture-package-v2' or index.get('hardware') != 'npu' or index.get('plan_sha256') != checksum:
        raise ValueError('NPU 多 rank 索引与指定计划不符')
    members = {}
    for row in index['ranks']:
        file = checked(path.parent, row['package'])
        child = read(file)
        rank = row['rank']
        if rank in members or child['rank'] != rank or child['forward_id'] != row['forward_id']:
            raise ValueError('NPU 子包的 rank 或前向身份不对应')
        native = read(checked(file.parent, child['native_index']))
        if native['tensors'] != child['tensors'] or native['execution']['device'] != plan['topology']['npu']['devices'][rank]:
            raise ValueError('NPU 原件及物理身份不一致')
        members[rank] = (file.parent, child, native)
    if set(members) != set(plan['ranks']):
        raise ValueError('需要完整 NPU 包作为本次合成源')
    return index, members


def perturb(path):
    tensor = torch.load(path, weights_only=True, map_location='cpu')
    value = tensor.float().clone() if tensor.is_floating_point() else tensor.clone()
    old = value.flatten()[0].item()
    value.reshape(-1)[0] = not old if tensor.dtype == torch.bool else -32 if old >= 0 else 32
    torch.save(value.to(tensor.dtype).contiguous(), path)


def gpu_name(call, native):
    if call['kind'] == 'api':
        suffix = re.search(r'\.\d+\.forward$', native).group()
        return call['gpu']['name'] + suffix
    physical = call['gpu']['name']
    owner = call['gpu']['owner']
    if owner and physical != owner and not physical.startswith(owner+'.'):
        physical = owner+'.'+physical
    return 'Module.' + physical + re.search(r'\.[^.]+\.forward\.\d+$', native).group()


def mirror_slot(folder, rank, call, slot, members, number):
    # 逻辑映射可以合法交换两端的物理 rank。
    layout = slot['tp_layout']['gpu'][rank]
    peers = [r for r, part in enumerate(slot['tp_layout']['npu']) if part == layout]
    nrank = rank if rank in peers else peers[0]
    base, child, _ = members[nrank]
    matches = [row for row in child['tensors'] if (row['call'],row['slot']) == (call['id'],slot['id'])]
    if len(matches) != 1 or matches[0].get('logical_partition') != layout:
        raise ValueError('NPU 原件缺少该逻辑分片')
    source = matches[0]
    original = checked(base, source)
    path = folder / (str(number)+'.pt')
    if original.suffix == '.npy':
        import numpy as np
        torch.save(torch.from_numpy(np.load(original, allow_pickle=False)).clone().contiguous(), path)
    elif original.suffix == '.pt':
        shutil.copyfile(original, path)
    else:
        raise ValueError('不支持的原件格式')
    return {**source, 'path':path.name, 'sha256':digest(path), 'argument':slot['gpu'],
            'native_name':gpu_name(call, source['native_name']), 'native_parent':call['gpu']['owner'],
            **{k:call['gpu'][k] for k in ('scalar_args','arguments_complete') if k in call['gpu']}}


def local_prediction(root, folder, prediction):
    result = deepcopy(prediction)
    for key in ('raw_logits','processed_probs'):
        row = result[key]
        if isinstance(row, dict):
            src = checked(root, row)
            dest = folder / src.name
            src.rename(dest)
            row['path'] = dest.name
            prediction[key]['path'] = str(dest.relative_to(root))
    return result


def mirror_rank(root, index, members, plan, rank, mode):
    folder = root / f'rank-{rank}'
    folder.mkdir()
    rows = []
    for call in plan['calls']:
        for slot in call['slots']:
            rows.append(mirror_slot(folder, rank, call, slot, members, len(rows)))
    if mode == 'rank1-mismatch' and rank == 1:
        outputs = { (call['id'], slot['id']) for call in plan['calls'] for slot in call['slots'] if slot['role'] == 'output'}
        row = next(item for item in rows if (item['call'],item['slot']) in outputs)
        path = folder/row['path']
        perturb(path)
        row['sha256'] = digest(path)
    base, original, native = members[rank]
    execution = {**native['execution'], 'rank':rank, 'trace_id':index['trace_id'], 'internal_id':'synthetic-engine-request',
                 'device':plan['topology']['gpu']['devices'][rank], 'versions':plan['runtime_versions']['gpu']}
    ident = {'hardware':'gpu', 'plan_sha256':index['plan_sha256'], 'forward_id':index['forward_id'], 'rank':rank}
    origin = {**ident, **execution, 'tensors':rows}
    child_prediction = {}
    if rank == index['output_rank']:
        observed = local_prediction(root, folder, index['prediction'])
        child_prediction['prediction'] = observed
        origin['prediction'] = observed
    frame = write(folder/'frame.json', origin, folder)
    native_ref = write(folder/'native.json', {**ident, 'format':'tensor-native-index-v1','tensors':rows,
                                              'execution':execution, 'native_frame':frame}, folder)
    child = {key:index[key] for key in ('case','model_identity','position','phase','prefix_token_ids','prompt_token_ids','trace_id')}
    bundle_ref = write(folder/'bundle.json', {**child, **ident, **child_prediction, 'format':'tensor-bundle-v1', 'evidence_kind':'synthetic',
                                               'tensors':rows, 'native_index':native_ref}, root)
    return {'rank':rank, 'forward_id':ident['forward_id'], 'package':bundle_ref}


def mirror(npu_path, plan_path, root, mode):
    plan = read(plan_path)
    original, members = source_members(npu_path, plan, digest(plan_path))
    root.mkdir(parents=True, exist_ok=False)
    keys = ('case','model_identity','position','phase','prefix_token_ids','prompt_token_ids','plan_sha256')
    index = {**{key:original[key] for key in keys}, 'trace_id':'synthetic-gpu-trace',
             'format':'tensor-capture-package-v2', 'hardware':'gpu', 'evidence_kind':'synthetic',
             'topology':plan['topology']['gpu'], 'prediction':global_prediction(plan, root),
             'world_size':len(plan['ranks']), 'output_rank':0, 'forward_id':'synthetic-forward',
             'synthetic_source':{'path':str(npu_path), 'sha256':digest(npu_path)}}
    event = {'trace_id':index['trace_id'], 'internal_id':'synthetic-engine-request', 'forward_id':index['forward_id'],
             'output_index':plan['position']-1, 'token_id':index['prediction']['token_id']}
    index['accepted'] = write(root/'accepted.json', event, root)
    index['ranks'] = [mirror_rank(root, index, members, plan, rank, mode) for rank in plan['ranks']
                      if mode != 'missing-rank1' or rank != 1]
    return write(root/'index.json', index)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npu', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', choices=('match','rank1-mismatch','missing-rank1'), default='match')
    args = parser.parse_args()
    print(json.dumps(mirror(args.npu.resolve(), args.plan.resolve(), args.output.resolve(), args.mode)))
