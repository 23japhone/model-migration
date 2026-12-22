"""按 rank 将模块调用、输入和原生 dump 绑定到同一实际接受的出词前向。"""
import re

from ....evidence import write_json
from ..adapters.state import read
from ..adapters.diagnostic.snapshots import input_digest
from ..generation.tensor_alignment import target_prediction
from ..parallel.precision import timeline
from ..parallel.target_tensors import target_frame
from ..session_receipt import completed_forwards
from ..tensors import file_ref
from .native import package
from .component import identity
from .graph import replay_evidence
from .collectives import attach
from . import w8a8


def locate(node, folder, *, output=False):
    if isinstance(node, list):
        return [locate(value,folder,output=output) for value in node]
    if not isinstance(node, dict):
        return node
    if node.get('kind') == 'tensor' and {'sha256','shape','dtype','value_sha256'} <= node.keys():
        if not re.fullmatch(r'module-tensor-[0-9]+\.pt',node['path']):
            raise ValueError('模块 Tensor 文件名无效')
        try:
            src = file_ref(folder/node['path'],folder)
            if src['sha256'] != node['sha256']:
                raise ValueError('模块 Tensor 实物摘要不同')
        except (ValueError, OSError) as error:
            if output:
                return {'kind':'unavailable','reason':str(error)}
            raise
        return {**node, **src}
    return {k:locate(v,folder,output=output) for k,v in node.items()}


def check_input(row):
    raw = input_digest(row['args'],row['kwargs'])
    if raw!=row.get('physical_input_sha256',row['input_sha256']):
        raise ValueError('实际模块前置输入与 worker 的调用摘要不同')
    if 'physical_input_sha256' in row:
        from ..adapters.aclgraph.diagnostic.state_identity import match_input
        operator = row['reference_hint']['operator']
        if match_input(operator,row['args'],row['kwargs'])!=row['input_sha256']:
            raise ValueError('GDN 实际状态值或输入身份不符')


def rank_rows(directory, frame, native, plan):
    rows, gaps = [], list(frame['tensor_errors'])
    allowed = plan['targets']
    for row in frame['tensors']:
        identity = {k:row.get(k) for k in ('rank','module_path','occurrence','input_sha256')}
        try:
            if row['rank'] != frame['rank']:
                raise ValueError('模块发生在其它 rank')
            if plan['level'] == 'L0':
                check_input(row)
                values = {k:locate(v,directory,output=(k == 'output')) for k,v in row.items()}
                rows.append({**values,'forward_id':frame['forward_id']})
                continue
            if row.get('w8a8_peer'):
                rows.append(w8a8.seal_peer(row, identity, directory, plan, frame['forward_id'], locate, check_input))
                continue
            if identity not in allowed:
                raise ValueError('L1 API 未绑定所选失败模块的输入')
            if 'original_graph_trace' in plan or row.get('state_backend') == 'eager':
                rows.append(seal_graph_row(row, directory, frame['forward_id']))
                continue
            if 'w8a8' in row:
                rows.append(seal_w8a8(row, directory, native, frame['forward_id']))
                continue
            bundle, issues = package(row,native,directory/f"module-{row['ordinal']}")
            rows.append({**row,**bundle,'forward_id':frame['forward_id']})
            gaps.extend({**identity,**gap} for gap in issues)
        except (OSError, ValueError, KeyError, TypeError) as error:
            gaps.append({**identity,'reason':str(error)})
    return rows,gaps


def seal_graph_row(row, directory, forward):
    from .graph_dump import package as isolated_dump
    if 'w8a8' in row:
        check_input(row)
    actual = locate(row,directory)
    if 'physical_input_sha256' in actual:
        operator = actual['reference_hint']['operator']
        state_api, = [api for api in actual['graph_apis'] if api['operator']==operator]
        check_input({**actual,'args':state_api['args'],'kwargs':state_api['kwargs']})
    try:
        actual.update(isolated_dump(actual,directory/f"module-{row['ordinal']}"))
    except (ValueError,OSError,TypeError,KeyError) as error:
        actual['isolated_unavailable'] = str(error)
    return {**actual,'forward_id':forward}


def seal_w8a8(row, directory, native, forward):
    check_input(row)
    actual = locate(row, directory, output=True)
    try:
        bundle, issues = package(row, native, directory/f"module-{row['ordinal']}")
        actual.update(bundle, native_gaps=issues)
    except (ValueError, OSError, TypeError, KeyError) as error:
        actual.update(api_names=[], isolated_unavailable=str(error))
    return {**actual, 'forward_id':forward}


def rank_directories(folder, intent, ready, mapped, tokens, plan):
    members = ready.get('rank_workers')
    if members:
        entries = timeline(folder,intent,ready,mapped,tokens,target_index=plan['position']-1)
        target, = [e for e,_ in entries if e['output_index'] == plan['position']-1]
        return [(folder/f"rank{m['rank']}",m) for m in members],target['forward_id']
    completed_forwards(folder)
    if str(ready['physical_id']) != plan['topology']['npu']['devices'][0]:
        raise ValueError('目标前向的单卡物理设备不同')
    return [(folder,ready)], read(folder/'target-frame.json')['forward_id']


def seal_bundle(folder, intent, ready, mapped, tokens, plan):
    prefix = mapped['prompt_ids'] + tokens[:plan['position']-1]
    if (mapped['prompt_ids'] != plan['prompt_token_ids'] or prefix != plan['prefix_token_ids'] or len(tokens) < plan['position']):
        path = folder/'module-capture.json'
        write_json(path, {**identity(plan),
                          'level':plan['level'],'targets':plan['targets'],'case':plan['case'],'position':plan['position'],
                          'replay_status':'not_reproduced','prompt_token_ids':mapped['prompt_ids'],
                          'prefix_token_ids':prefix,'accepted_token_ids':tokens,'trace_id':intent['trace_id']})
        return path
    dirs, fid = rank_directories(folder,intent,ready,mapped,tokens,plan)
    output = dirs[0][0]
    versions = read(output/f"prediction-{plan['position']-1}.json")['versions']
    if not all(versions.get(k)==v for k,v in plan['runtime_versions']['npu'].items()):
        raise ValueError('实际出词 worker 与部署版本不一致')
    actual_plan = {**plan,'runtime_versions':{'npu':versions}}
    actual, prediction = target_prediction(output,mapped,tokens,actual_plan,ready['vocab_size'],request_folder=folder, protocol=ready.get('capture_protocol', 1))
    if actual['forward_id'] != fid:
        raise ValueError('目标预测与实际调度前向不同')
    for key in ('raw_logits','processed_probs'):
        prediction[key]['path'] = str(output/prediction[key]['path'])
    common = {'forward_id':fid,'plan_sha256':intent['tensor_plan']['sha256'],'position':plan['position']}
    modules, uncovered, frames = [], [], []
    for directory, member in dirs:
        rank = member['rank']
        frame, origin = target_frame(directory,fid,common,versions,member,prediction if rank == 0 and len(dirs)>1 else None)
        if read(directory/('end-'+fid+'.json'))['status'] != 'completed':
            raise ValueError('目标模块前向未成功返回')
        frames.append(file_ref(origin,directory))
        native = folder.parent/'dump'/'native'/f"step{frame.get('native_step')}"/f'rank{rank}'
        rows, gaps = rank_rows(directory,frame,native,plan)
        if 'original_graph_trace' in plan:
            from .graph import bind_rows
            bind_rows(frame,rows)
        modules.extend(rows)
        uncovered.extend(gaps)
    attach(plan,modules,frames,fid,len(dirs))
    modules = w8a8.attach(plan, modules)
    result = {k:plan[k] for k in ('level','targets','case','position','phase','prompt_token_ids',
                                 'prefix_token_ids','model_identity')}
    if 'w8a8_mode' in plan:
        result['w8a8_mode'] = plan['w8a8_mode']
    result.update(replay_evidence(folder,ready,tokens,plan,prediction))
    path = folder/'module-capture.json'
    write_json(path, {**result,**identity(plan),'modules':modules,
                      'uncovered':uncovered,'topology':plan['topology']['npu'],'prediction':prediction,
                      'runtime_versions':versions,'frames':frames,'forward_id':fid,'trace_id':intent['trace_id']})
    return path
