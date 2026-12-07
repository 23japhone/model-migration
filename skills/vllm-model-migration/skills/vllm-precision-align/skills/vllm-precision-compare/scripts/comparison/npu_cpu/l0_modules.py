"""从固定类及采集时的构造属性、状态重建同语义 CPU 模块。"""
import math

from .l0_data import operands


ACTIVATIONS = {'Identity': (), 'ReLU': ('inplace',), 'SiLU': ('inplace',), 'Sigmoid': (),
               'Tanh': (), 'GELU': ('approximate',), 'Softmax': ('dim',),
               'LeakyReLU': ('negative_slope', 'inplace'), 'Dropout': ('p', 'inplace')}


def flag(hint, name):
    value = hint[name]
    if type(value) is not bool:
        raise ValueError('缺少实际模块布尔属性 ' + name)
    return value


def scalar(value):
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError('需要有限的真实模块属性')
    return float(value)


def normalized_shape(hint):
    shape = hint['normalized_shape']
    if not isinstance(shape, list) or not shape or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError('缺少实际 normalized_shape')
    return shape


def new_module(cls, hint, state, torch):
    if cls is torch.nn.Linear:
        out_features, in_features = state['weight'].shape
        return cls(in_features, out_features, bias=flag(hint, 'has_bias'), device='meta')
    if cls is torch.nn.Embedding:
        n, dim = state['weight'].shape
        max_norm = hint['max_norm']
        return cls(n, dim, padding_idx=hint['padding_idx'], max_norm=None if max_norm is None else scalar(max_norm),
                   norm_type=scalar(hint['norm_type']), scale_grad_by_freq=flag(hint, 'scale_grad_by_freq'),
                   sparse=flag(hint, 'sparse'), device='meta')
    attrs = {'normalized_shape': normalized_shape(hint), 'elementwise_affine': flag(hint, 'elementwise_affine')}
    attrs['eps'] = None if cls.__name__ == 'RMSNorm' and hint['eps'] is None else scalar(hint['eps'])
    if cls is torch.nn.LayerNorm:
        attrs['bias'] = flag(hint, 'has_bias')
    return cls(**attrs, device='meta')


def variance_width(hint, state, x):
    if flag(hint, 'has_weight') != ('weight' in state) or set(state) - {'weight'}:
        raise ValueError('RMSNorm 权重与实际配置不匹配')
    size = hint['hidden_size']
    if type(size) is not int or x.shape[-1] != size or ('weight' in state and state['weight'].shape != (size,)):
        raise ValueError('RMSNorm 实际输入及权重维度不符')
    width = hint['variance_size_override']
    if width is not None and (type(width) is not int or not 0 < width <= size):
        raise ValueError('RMSNorm 方差通道范围无效')
    if 'weight' in state and state['weight'].dtype != x.dtype:
        raise ValueError('混合权重及激活精度的 RMSNorm 还需核实实际内核的舍入顺序')
    return width


def rms_equivalent(hint, state, torch, x, residual=None):
    width = variance_width(hint, state, x)
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype):
        raise ValueError('RMSNorm residual 的形状或 dtype 不匹配')
    vals = x.float()
    if residual is not None:
        vals = vals + residual.float()
    normalized = vals * torch.rsqrt(vals[..., :width].square().mean(dim=-1, keepdim=True) + scalar(hint['variance_epsilon']))
    result = normalized.to(x.dtype)
    if 'weight' in state:
        result = result * state['weight']
    return (result, vals.to(x.dtype)) if residual is not None else result


def activation(cls, h, training):
    attrs = {k: h[k] for k in ACTIVATIONS[cls.__name__]}
    if 'inplace' in attrs:
        attrs['inplace'] = flag(h, 'inplace')
    for attr in ('negative_slope', 'p'):
        if attr in attrs:
            attrs[attr] = scalar(attrs[attr])
    if cls.__name__ == 'Dropout' and training and attrs['p'] not in (0, 1):
        raise ValueError('训练态 Dropout 需要固定同一次随机掩码')
    return cls(**attrs)


def sequential(hint, state, torch):
    from collections import OrderedDict
    children = OrderedDict()
    descriptors = hint['children']
    if not isinstance(descriptors, list):
        raise ValueError('Sequential 的子模块顺序未冻结')
    for child in descriptors:
        name = child['name']
        if not isinstance(name, str) or not name or '.' in name or name in children:
            raise ValueError('Sequential 包含不合法或重复的子模块名')
        prefix = name + '.'
        substate = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        children[name] = native_module(child, substate, torch)
    return torch.nn.Sequential(children)


def native_module(row, state, torch):
    kind = row['reference_hint']['kind']
    training = row['training']
    if type(training) is not bool or not isinstance(kind, str):
        raise ValueError('缺少实际模块类型或训练状态')
    if kind == 'torch.nn.discovered':
        from .upstream.torch_layer import build
        return build(row, state, torch)
    name = kind.removeprefix('torch.nn.')
    supported = ACTIVATIONS.keys() | {'Sequential', 'Linear', 'Embedding', 'LayerNorm', 'RMSNorm'}
    if name not in supported or kind != 'torch.nn.' + name:
        raise ValueError(row['reference_hint'].get('reason') or '该模块未提供可核实的 CPU forward')
    cls = getattr(torch.nn, name, None)
    if cls is None or row['module_type'] != cls.__module__ + '.' + cls.__qualname__:
        raise ValueError('模块原始类型无法对应可信的 CPU forward')
    if name == 'Sequential':
        module = sequential(row['reference_hint'], state, torch)
    elif name in ACTIVATIONS:
        module = activation(cls, row['reference_hint'], training)
    else:
        module = new_module(cls, row['reference_hint'], state, torch)
    module.training = training
    module.load_state_dict(state, strict=True, assign=True)
    return module


def forward(row, torch):
    hint = row['reference_hint']
    if hint['kind'] == 'unresolved':
        raise ValueError(hint.get('reason') or '该模块未提供可核实的 CPU forward')
    args, kwargs, state = operands(row, torch)
    if hint['kind'] == 'vllm.RMSNorm' and row['module_type'] == 'vllm.model_executor.layers.layernorm.RMSNorm':
        return rms_equivalent(hint, state, torch, *args, **kwargs), 'verified_cpu_equivalent'
    module = native_module(row, state, torch)
    if hint['kind'] == 'torch.nn.discovered':
        from .upstream.torch_layer import deterministic_forward
        method = {'basis': 'torch_discovered_forward', 'reference': {
            'package': 'torch', 'version': str(torch.__version__), 'sha256': hint['forward_sha256'],
            'implementation': row['module_type'] + '.forward'}}
        return deterministic_forward(module, args, kwargs, torch), method
    if hint['kind'] == 'torch.nn.Sequential':
        from .upstream.torch_layer import deterministic_forward, needs_dispatch_guard
        if needs_dispatch_guard(hint):
            return deterministic_forward(module, args, kwargs, torch), 'same_module_cpu_forward'
    return module(*args, **kwargs), 'same_module_cpu_forward'
