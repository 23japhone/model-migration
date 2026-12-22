"""从可搬运的图前向文件重新构建完整输入，并逐 rank 绑定原始预测。"""
import hashlib
import json

from alignment.request import fields
from migration_contracts.packed_batch import BATCH_KEYS, layout as batch_layout
from . import replay


MissingTrace = replay.MissingTrace


def physical(record, root, members, seen, read):
    config = replay.configuration(record)
    if config is None:
        return None
    entries = record.get('graph_forwards', [])
    if not isinstance(entries,list):
        raise ValueError('GPU 图前向索引必须为数组')
    if not entries:
        raise MissingTrace('缺少物理前向')
    graph_keys = [{} for _ in members]
    inputs = record['prompt_token_ids'] + record['output_token_ids']
    cursor, index = 0, 0
    requests = set()
    accepted = {step['forward_id'] for step in record['native_forwards']}
    outputs = {}
    for ordinal,(fid,rows) in enumerate(ordered_frames(root,entries,members,seen,read)):
        identity = {'forward_id':fid,'forward_index':ordinal,'output_index':index}
        count,request = verify_ranks(rows,members,identity,config,graph_keys)
        requests.add(request)
        end = cursor + count
        if rows[0]['positions'] != list(range(cursor,end)) or rows[0]['input_ids'] != inputs[cursor:end]:
            raise ValueError('GPU 图前向遗漏、重复或替换输入/输出前文')
        cursor = end
        if fid in accepted:
            outputs[fid] = (ordinal,[frame_digest(row) for row in rows])
            index += 1
    if len(requests) != 1:
        raise ValueError('GPU 图索引未绑定到同一请求')
    if set(outputs) != accepted or cursor != len(inputs)-1:
        raise MissingTrace('GPU 图索引未覆盖完整请求、全部实际输入和接受前向')
    return outputs


def ordered_frames(root, entries, members, seen, read):
    previous = -1
    identities = set()
    missing = False
    for entry in entries:
        fid, rows = read_ranks(root,entry,members,seen,identities,read)
        index = rows[0]['forward_index']
        if type(index) is not int or index <= previous:
            raise ValueError('GPU 图前向次序无效或重复')
        if index != previous + 1:
            missing = True
        previous = index
        if not missing:
            yield fid, rows
    if missing:
        raise MissingTrace('GPU 图前向序列有缺口')


def read_ranks(root, entry, members, seen, identities, read):
    fields(entry, ('forward_id','ranks'))
    refs, fid = entry['ranks'],entry['forward_id']
    if not isinstance(fid,str) or not fid or fid in identities:
        raise ValueError('GPU 物理前向标识缺失或重复')
    identities.add(fid)
    if not isinstance(refs,list) or len(refs) > len(members):
        raise ValueError('GPU 图前向 rank 列表不符')
    if len(refs) < len(members) or None in refs:
        raise MissingTrace('GPU 图前向缺 rank')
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
    physical = batch_layout(first) if 'batch_members' in first else None
    batch_count = first['batch_num_tokens'] if physical else count
    batch_size = len(first['batch_members']) if physical else None
    for rank,(row,device) in enumerate(zip(rows,members)):
        fields(row, (*identity,*shared,'rank','device'), ('graph_execution','evidence_kind', *BATCH_KEYS, 'count'))
        expected = {**identity,'rank':rank,'device':device}
        if any(type(row[k]) is not type(v) or row[k] != v for k,v in expected.items()):
            raise ValueError('GPU 图前向与实际请求顺序、rank 或物理设备不符')
        if input_rows(row) != count or any(row[k] != first[k] for k in shared):
            raise ValueError('GPU 各 rank 的前向输入、选择行或请求不同')
        if (batch_layout(row) if 'batch_members' in row else None) != physical:
            raise ValueError('GPU 各 rank 的 packed 图输入布局不同')
        current = replay.verify(row.get('graph_execution'), batch_count, config, graph_keys[rank], batch_size)
        if layout is not None and layout != current:
            raise ValueError('GPU 各 rank 的描述符或回放段数不同')
        layout = current
    return count,(first['trace_id'], first['internal_id'])


def frame_digest(frame):
    keys = ('trace_id','internal_id','forward_id','forward_index','output_index',
            'positions','input_ids','logits_indices','rank','device','graph_execution')
    if 'batch_members' in frame:
        keys += BATCH_KEYS
    payload = json.dumps([frame[k] for k in keys], sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).digest()


def bind(outputs, frame, event, rank, gaps):
    if outputs is None:
        if 'graph_execution' in frame:
            gaps.add('GPU 图前向缺少完整图索引')
        return
    ordinal, ranks = outputs[event['forward_id']]
    if type(event.get('forward_index')) is not int or event['forward_index'] != ordinal:
        raise ValueError('GPU 调度接受事件与图前向次序不符')
    if 'graph_execution' not in frame:
        gaps.add(f'GPU 输出前向缺少 rank {rank} 的图回放记录')
        return
    if frame_digest(frame) != ranks[rank]:
        raise ValueError('GPU 预测未绑定同一请求同一 rank 的实际图回放')
