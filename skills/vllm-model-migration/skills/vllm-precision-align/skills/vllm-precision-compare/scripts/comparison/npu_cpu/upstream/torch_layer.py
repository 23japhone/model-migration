"""用当前解释器的原生类和现场状态重放可还原的 PyTorch 叶模块。"""
from decimal import Decimal
from functools import lru_cache
import hashlib
import inspect
import textwrap


@lru_cache(maxsize=256)
def source_digest(function):
    source = textwrap.dedent(inspect.getsource(function))
    return hashlib.sha256(source.encode()).hexdigest()


def build(row, state, torch):
    hint = row['reference_hint']
    name = hint['class']
    cls = getattr(torch.nn, name, None)
    if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module) or not cls.__module__.startswith('torch.nn.modules.'):
        raise ValueError('当前 torch.nn 缺少采集的原生模块')
    if row['module_type'] != cls.__module__ + '.' + cls.__qualname__ or row['training'] is not False:
        raise ValueError('原生类或推理状态与采集不符')
    if source_digest(cls.forward) != hint['forward_sha256']:
        raise ValueError('当前原生 forward 与现场实现不同')
    attrs = {k: float(v) if isinstance(v, Decimal) else v for k, v in hint['constructor'].items()}
    signature = inspect.signature(cls)
    if set(attrs) != signature.parameters.keys() - {'device', 'dtype'}:
        raise ValueError('未完整绑定原生层的当前构造签名')
    signature.bind(**attrs)
    with torch.device('meta'):
        module = cls(**attrs)
    for key, tensor in module.state_dict().items():
        if key not in state or tensor.shape != state[key].shape:
            raise ValueError('原生层权重或缓冲区缺失或形状不同 ' + key)
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval()


def needs_dispatch_guard(hint):
    if hint['kind'] == 'torch.nn.discovered':
        return True
    return any(needs_dispatch_guard(child['reference_hint']) for child in hint.get('children', ()))


def deterministic_forward(module, args, kwargs, torch):
    try:
        from torch.utils._python_dispatch import TorchDispatchMode
        random_op = torch.Tag.nondeterministic_seeded
    except (ImportError, AttributeError) as error:
        raise ValueError('当前 PyTorch 无法校验前向的随机状态') from error

    class Deterministic(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if random_op in func.tags:
                raise ValueError('原生前向需要现场随机状态')
            return func(*args, **(kwargs or {}))

    with Deterministic():
        return module(*args, **kwargs)
