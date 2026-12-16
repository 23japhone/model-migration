"""绑定第三层图前向、执行边界以及真实图外更新的来源。"""
from ....evidence import read_bound


def verify_workers(ready):
    members = ready.get('rank_workers',[ready])
    for rank,m in enumerate(members):
        if (m.get('rank')!=rank or m.get('mode')!='aclgraph' or not m.get('graph_diagnostic')
                or m.get('synchronous') is not (ready.get('continuous_batching', {}).get('scheduling_mode') != 'async') or m['graph']['requested_mode'] not in ('FULL','PIECEWISE')):
            raise ValueError('图诊断需要所有实际 rank 在捕图前安装诊断观察点')


def verify_plan(plan, ready):
    graph = plan.get('original_graph_trace')
    if ready.get('mode')=='aclgraph' or ready.get('graph'):
        verify_workers(ready)
        if plan.get('format')!='npu-cpu-worker-plan-v1' or not graph:
            raise ValueError('图采集需要绑定原始 Token 图轨迹的诊断计划')
        trace = read_bound(graph)
        if trace['requested_mode'] != ready['graph']['requested_mode'] or trace['tp_size'] != plan['topology']['npu']['tp_size']:
            raise ValueError('部署图模式或 TP 规模与原请求不同')
    elif graph:
        raise ValueError('图诊断请求无法在 Eager worker 上复现')


def execution(source, events, fid):
    kind = source['kind']
    if kind=='cross_segment':
        execution(source['input'],events,fid)
        execution(source['output'],events,fid)
    elif kind=='outside_graph':
        if source['forward_id'] != fid:
            raise ValueError('图外执行归属其他前向')
    elif kind!='graph' or (source['graph_id'],source['ordinal']) not in events:
        raise ValueError('图观察点没有对应此 rank 的实际 replay')


def bind_rows(frame, rows):
    if not frame['replays'] or frame['replay_errors'] or frame['errors']:
        raise ValueError('目标前向实际图重放不完整')
    events = {(e['graph_id'],e['ordinal']) for e in frame['replays']}
    for row in rows:
        execution(row['execution'],events,frame['forward_id'])
        if 'w8a8' in row:
            for boundary in ('quantize','matmul','collective'):
                if boundary in row['w8a8']:
                    execution(row['w8a8'][boundary]['execution'],events,frame['forward_id'])
        for api in row.get('graph_apis',[]):
            execution(api['execution'],events,frame['forward_id'])


def replay_evidence(folder, ready, tokens, plan, prediction):
    if 'original_graph_trace' not in plan:
        return {}
    from ..aclgraph.trace import seal_trace
    trace = seal_trace(folder,ready,tokens)
    result = {'graph_trace':trace}
    if 'component_probe' in plan:
        from .component import reproduction
        result['reproduction'] = reproduction(plan,prediction,trace)
    return result
