"""从可搬运的图前向文件重新构建完整输入，并逐 rank 绑定原始预测。"""
import hashlib
import json

from alignment.request import fields
from . import replay


def physical(record, root, members, seen, read):
    config = replay.configuration(record)
    if config is None:
        return None
    entries = record['graph_forwards']
    if not isinstance(entries,list) or not entries:
        raise ValueError('GPU 图预测缺少全部物理前向')
    graph_keys = [{} for _ in members]
    inputs = record['prompt_token_ids'] + record['output_token_ids']
    cursor, index = 0, 0
    identities, requests = set(), set()
    accepted = {step['forward_id'] for step in record['native_forwards']}
    outputs = {}
    for ordinal,entry in enumerate(entries):
        fid, rows = read_ranks(root,entry,members,seen,identities,read)
        identity = {'forward_id':fid,'forward_index':ordinal,'output_index':index,'evidence_kind':'runtime'}
        count,request = verify_ranks(rows,members,identity,config,graph_keys)
        requests.add(request)
        end = cursor + count
        if rows[0]['positions'] != list(range(cursor,end)) or rows[0]['input_ids'] != inputs[cursor:end]:
            raise ValueError('GPU 图前向遗漏、重复或替换输入/输出前文')
        cursor = end
        if fid in accepted:
            outputs[fid] = (ordinal,[frame_digest(row) for row in rows])
            index += 1
    if set(outputs) != accepted or len(requests) != 1 or cursor != len(inputs)-1:
        raise ValueError('GPU 图索引未覆盖完整请求、全部实际输入和接受前向')
    return outputs


def read_ranks(root, entry, members, seen, identities, read):
    fields(entry, ('forward_id','ranks'))
    refs, fid = entry['ranks'],entry['forward_id']
    if not isinstance(fid,str) or not fid or fid in identities:
        raise ValueError('GPU 物理前向标识缺失或重复')
    identities.add(fid)
    if not isinstance(refs,list) or len(refs) != len(members):
        raise ValueError('GPU 图前向缺 rank')
    return fid,[read(root,ref,seen)[0] for ref in refs]


def input_rows(row):
    for key in ('positions','input_ids','logits_indices'):
        values = row[key]
        if not isinstance(values,list) or any(type(v) is not int or v < 0 for v in values):
            raise ValueError('GPU 图前向输入行或 logits 索引无效')
    count = len(row['positions'])
    if count == 0 or len(row['input_ids']) != count or any(v >= count for v in row['logits_indices']):
        raise ValueError('GPU 图前向有效行与实际调度不一致')
    return count


def verify_ranks(rows, members, identity, config, graph_keys):
    first = rows[0]
    count = input_rows(first)
    shared = ('input_ids','positions','logits_indices','trace_id','internal_id')
    layout = None
    for rank,(row,device) in enumerate(zip(rows,members)):
        fields(row, (*identity,*shared,'rank','device','graph_execution'))
        expected = {**identity,'rank':rank,'device':device}
        if any(type(row[k]) is not type(v) or row[k] != v for k,v in expected.items()):
            raise ValueError('GPU 图前向与实际请求顺序、rank 或物理设备不符')
        if input_rows(row) != count or any(row[k] != first[k] for k in shared):
            raise ValueError('GPU 各 rank 的前向输入、选择行或请求不同')
        current = replay.verify(row['graph_execution'],count,config,graph_keys[rank])
        if layout is not None and layout != current:
            raise ValueError('GPU 各 rank 的描述符或回放段数不同')
        layout = current
    return count,(first['trace_id'], first['internal_id'])


def frame_digest(frame):
    keys = ('trace_id','internal_id','forward_id','forward_index','output_index','evidence_kind',
            'positions','input_ids','logits_indices','rank','device','graph_execution')
    payload = json.dumps([frame[k] for k in keys], sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).digest()


def bind(outputs, frame, event, rank):
    if outputs is None:
        if 'graph_execution' in frame:
            raise ValueError('GPU 原始预测含图回放但缺完整图索引')
        return
    ordinal, ranks = outputs[event['forward_id']]
    if type(event.get('forward_index')) is not int or event['forward_index'] != ordinal:
        raise ValueError('GPU 调度接受事件与图前向次序不符')
    if frame_digest(frame) != ranks[rank]:
        raise ValueError('GPU 预测未绑定同一请求同一 rank 的实际图回放')
