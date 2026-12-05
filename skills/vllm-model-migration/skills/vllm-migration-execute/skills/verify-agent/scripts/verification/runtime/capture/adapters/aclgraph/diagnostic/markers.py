"""用有副作用的自定义算子把模块边界保留到实际设备图捕获。"""
from functools import partial
from contextvars import ContextVar

current = ContextVar('graph_diagnostic', default=None)
_library = None


def mark(tensors, path, side, layout):
    observer = current.get()
    if observer is not None:
        observer.marker(tensors, path, side, layout)


def register():
    global _library
    if _library is None:
        import torch
        from torch.fx.node import has_side_effect
        _library = torch.library.Library('migration_diag', 'DEF')
        _library.define('edge(Tensor?[] values, str path, str side, str layout) -> ()')
        for backend in ('PrivateUse1', 'CPU'):
            _library.impl('edge', mark, backend)
        _library.impl('edge', lambda *args: None, 'Meta')
        has_side_effect(torch.ops.migration_diag.edge.default)


def begin(path, module, args, kwargs):
    import torch
    if kwargs:
        # 固定顺序并保留参数名，CPU 必须能按同一签名绑定。
        keys = list(kwargs)
        values = list(args) + [kwargs[key] for key in keys]
        layout = ','.join(keys)
    else:
        values, layout = list(args), ''
    torch.ops.migration_diag.edge(values, path, 'input', layout)


def end(path, module, args, output):
    import torch
    if isinstance(output, tuple):
        torch.ops.migration_diag.edge(list(output), path, 'output', 'tuple')
    else:
        torch.ops.migration_diag.edge([output], path, 'output', 'tensor')


def install(path, module):
    module.register_forward_pre_hook(partial(begin, path), with_kwargs=True)
    module.register_forward_hook(partial(end, path))
