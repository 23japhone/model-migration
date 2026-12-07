"""只在目标实例的已审核 Python 方法内观察原调用，离开 forward 即恢复。"""
from contextlib import ExitStack
from functools import wraps
from types import FunctionType, MethodType

from .snapshots import observer_only


class Names:
    """代理指定的模块属性，其余属性交还原对象。"""
    def __init__(self, original, **override):
        self.original = original
        self.override = override

    def __getattr__(self, name):
        if name in self.override:
            return self.override[name]
        return getattr(self.original, name)


def local_call(bound, overrides):
    function = getattr(bound, '__func__', bound)
    namespace = {**function.__globals__, **overrides}
    local = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    local.__kwdefaults__ = function.__kwdefaults__
    return MethodType(local, bound.__self__) if isinstance(bound, MethodType) else local


def bind_method(stack, owner, name, reference, replacement):
    local = local_call(getattr(owner, name), {reference: replacement})
    replace_method(stack, owner, name, local)


def replace_method(stack, owner, name, local):
    if name in vars(owner):
        stack.callback(setattr, owner, name, vars(owner)[name])
    else:
        stack.callback(delattr, owner, name)
    setattr(owner, name, local)


def around(original, label, seen, errors, before, after=None):
    @wraps(original)
    def observed(*args, **kwargs):
        seen.append(label)
        ready = False
        try:
            with observer_only():
                before(kwargs)
                ready = True
        except Exception as error:
            errors.append(f'{label} before: {error}')
        result = original(*args, **kwargs)
        if ready and after:
            try:
                with observer_only():
                    after()
            except Exception as error:
                errors.append(f'{label} after: {error}')
        return result
    return observed


def bind_attention(stack, impl, capture, seen, errors):
    device = impl.reshape_and_cache.__func__.__globals__['DeviceOperator']
    write = around(device.reshape_and_cache, 'reshape_and_cache', seen, errors, capture.before_write, capture.after_write)
    bind_method(stack, impl, 'reshape_and_cache', 'DeviceOperator', Names(device, reshape_and_cache=write))
    bind_attention_reads(stack, impl, seen, errors, capture.read)


def bind_attention_reads(stack, impl, seen, errors, observe):
    from importlib import import_module
    from .native import intercept
    method = 'forward_fused_infer_attention'
    original = getattr(impl, method)
    npu = original.__func__.__globals__.get('torch_npu') or import_module('torch_npu')

    @wraps(original)
    def forward(*args, **kwargs):
        def decorate(op):
            return around(op, 'fia', seen, errors, observe)
        with ExitStack() as observation:
            try:
                observation.enter_context(intercept(npu, 'npu_fused_infer_attention_score', decorate))
            except (AttributeError, TypeError) as error:
                errors.append('无法观察注意力读取算子 ' + str(error))
            return original(*args, **kwargs)
    replace_method(stack, impl, method, forward)


def bind_gdn(stack, layer, capture, seen, errors):
    torch = layer._forward_core.__func__.__globals__['torch']
    ops = torch.ops._C_ascend
    wrappers = {}
    for name, op in [('conv', 'npu_causal_conv1d_custom'), ('ssm', 'npu_recurrent_gated_delta_rule')]:
        wrappers[op] = around(getattr(ops, op), op, seen, errors,
                              lambda args, name=name: capture.before(name, args),
                              lambda name=name: capture.after(name))
    local = Names(torch, ops=Names(torch.ops, _C_ascend=Names(ops, **wrappers)))
    bind_method(stack, layer, '_forward_core', 'torch', local)
