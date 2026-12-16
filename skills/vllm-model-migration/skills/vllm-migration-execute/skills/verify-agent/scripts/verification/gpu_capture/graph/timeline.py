"""封存含无输出 prefill 块在内的每次物理前向和每个 TP rank 的 CUDA 原件。"""
import json

from .replay import replay_order


def compare_ranks(rows, mode):
    if any((row.get('graph_execution') or {}).get('replays') in (None, []) for row in rows):
        raise MissingTrace('GPU 图前向缺少 replay 记录')
    first = rows[0]
    reference = first['graph_execution']
    fields = ('trace_id','internal_id','forward_id','forward_index','output_index','input_ids','positions','logits_indices')
    for row in rows:
        graph = row['graph_execution']
        if any(row[k] != first[k] for k in fields) or graph['descriptor'] != reference['descriptor']:
            raise ValueError('GPU TP 各 rank 的图前向身份、输入或描述符不一致')
        if (graph['mode'] != mode or graph['descriptor'] is None
                or graph['descriptor']['num_tokens'] < row.get('batch_num_tokens', len(row['positions']))):
            raise ValueError('CUDA 图模式或填充后的描述符与实际输入不符')
        events = graph['replays']
        replay_order(events)
        if len(events) != len(reference['replays']) or (mode == 'FULL' and len(events) != 1):
            raise ValueError('GPU TP 各 rank 的图段覆盖不一致')


class MissingTrace(ValueError):
    """图轨迹有缺项，已接受的最终预测仍可独立封存。"""


def rank_files(folder, devices):
    roots = [folder/f'rank-{rank}' for rank in range(len(devices))]
    counts = {len(list(root.glob('graph-*.json'))) for root in roots}
    if len(counts) != 1:
        raise MissingTrace('GPU TP 图前向个数不同')
    for index in range(counts.pop()):
        yield [root/f'graph-{index}.json' for root in roots]


def accepted_frame(folder, rows, event, index):
    if event['forward_index'] != index:
        raise ValueError('GPU 图前向顺序与实际接受结果不同')
    for rank,frame in enumerate(rows):
        path = folder/f'rank-{rank}'/f"frame-{event['output_index']}.json"
        pred = json.loads(path.read_bytes())
        if any(pred[k] != value for k,value in frame.items() if k != 'evidence_kind'):
            raise ValueError('GPU 图前向与实际接受 Token 的原始预测前向不同')


def rank_identity(rows, options, internal, index):
    for rank,frame in enumerate(rows):
        expected = {'rank':rank,'device':options['devices'][rank],'trace_id':options['trace_id'],
                    'internal_id':internal,'forward_index':index}
        if any(frame[k] != value for k,value in expected.items()):
            raise ValueError('GPU 图前向与当前 rank、请求或顺序不同')


def timeline(folder, options, accepted, tokens, reference):
    inputs = options['prompt_token_ids'] + tokens
    physical = []
    cursor = 0
    pending = {event['forward_id']:event for event in accepted}
    for index,paths in enumerate(rank_files(folder,options['devices'])):
        rows = [json.loads(path.read_bytes()) for path in paths]
        rank_identity(rows,options,accepted[0]['internal_id'],index)
        compare_ranks(rows,options['graph_mode'])
        row = rows[0]
        end = cursor + len(row['positions'])
        if row['positions'] != list(range(cursor,end)) or row['input_ids'] != inputs[cursor:end]:
            raise ValueError('GPU 图前向没有覆盖冻结输入或已接受的前文')
        if row['output_index'] != len(accepted) - len(pending):
            raise ValueError('GPU 图前向顺序与已接受输出不同')
        event = pending.pop(row['forward_id'],None)
        if event is not None:
            accepted_frame(folder,rows,event,index)
        cursor = end
        physical.append({'forward_id':row['forward_id'],'ranks':[reference(p,folder) for p in paths]})
    if pending or cursor != len(inputs) - 1:
        raise MissingTrace('GPU 图前向未覆盖完整请求及接受结果')
    return {'graph_mode':options['graph_mode'],'graph_forwards':physical}
