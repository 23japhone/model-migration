"""记录目标图对象的原生捕图区间，排除 wrapper 预热调用。"""
from functools import wraps

from ..aclgraph.replay import capturing


def install(graph_cls):
    begin = getattr(graph_cls, 'capture_begin', None)
    end = getattr(graph_cls, 'capture_end', None)
    if not callable(begin) or not callable(end):
        return

    @wraps(begin)
    def started(graph, *args, **kwargs):
        result = begin(graph, *args, **kwargs)
        binding = capturing.get()
        if binding is not None:
            binding['active_quant_graph'] = graph
        return result

    @wraps(end)
    def completed(graph, *args, **kwargs):
        binding = capturing.get()
        try:
            return end(graph, *args, **kwargs)
        finally:
            if binding is not None and binding.get('active_quant_graph') is graph:
                binding.pop('active_quant_graph')
    graph_cls.capture_begin, graph_cls.capture_end = started, completed
