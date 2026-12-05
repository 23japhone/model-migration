"""在 vLLM 0.20.2 已加载的 CUDA 图条目上观察当前模型前向的真实 replay。"""
from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import patch


def concrete_graphs(native, context, mode):
    descriptor = context.batch_descriptor
    graphs = {}
    for owner in list(native.CUDAGraphWrapper._all_instances):
        if owner.runtime_mode != context.cudagraph_runtime_mode:
            continue
        entry = owner.concrete_cudagraph_entries.get(descriptor)
        if entry is None or entry.cudagraph is None:
            continue
        if entry.batch_descriptor != descriptor or id(entry.cudagraph) in graphs:
            raise ValueError('CUDA Graph 对象未唯一绑定当前批描述符')
        piece, total = 0, 1
        if mode == 'PIECEWISE':
            piece = owner.runnable.piecewise_compile_index
            total = owner.runnable.total_piecewise_compiles
        graphs[id(entry.cudagraph)] = (piece, total)
    return graphs


def replay_order(events):
    if not events:
        raise ValueError('模型前向没有实际 CUDA Graph replay')
    expected = len(events)
    for ordinal, event in enumerate(events):
        if (event['piece_count'], event['piece_index']) != (expected, ordinal):
            raise ValueError('CUDA Graph replay 缺少图段、重复或与编译顺序不符')


@contextmanager
def observe(native, mode, *, preserve_score_on_fallback=False):
    context = native.get_forward_context()
    if context.cudagraph_runtime_mode.name != mode or context.batch_descriptor is None:
        if preserve_score_on_fallback:
            yield {'mode':context.cudagraph_runtime_mode.name, 'descriptor':None, 'replays':[],
                   'uncovered':'请求的图模式没有在当前上下文生效'}
            return
        raise ValueError('GPU 当前物理前向回退或图模式与请求不同')
    graphs = concrete_graphs(native, context, mode)
    evidence = {'mode':mode, 'descriptor':asdict(context.batch_descriptor), 'replays':[]}
    graph_type = native.torch.cuda.CUDAGraph
    original = graph_type.replay

    def replay(graph, *args, **kwargs):
        identity = id(graph)
        if identity not in graphs:
            raise ValueError('实际 replay 的 CUDA 图与已捕获条目不符')
        result = original(graph, *args, **kwargs)
        piece, total = graphs[identity]
        events = evidence['replays']
        events.append({'ordinal':len(events), 'graph_id':hex(identity), 'piece_index':piece,
                       'piece_count':total})
        return result

    with patch.object(graph_type, 'replay', replay):
        yield evidence
    replay_order(evidence['replays'])
