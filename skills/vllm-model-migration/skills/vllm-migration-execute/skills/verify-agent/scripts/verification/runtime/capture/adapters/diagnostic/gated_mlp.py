"""为单卡 BF16 的合并门控投影、SiLU 乘法和降维投影记录现场绑定。"""
import ast
from functools import lru_cache
import hashlib
import inspect
import textwrap

from .reference import type_name

ROLES = ('gate_up_proj', 'act_fn', 'down_proj')
OPS = 'vllm_ascend.ops.'
PROJECTIONS = (OPS + 'linear.AscendMergedColumnParallelLinear', OPS + 'linear.AscendRowParallelLinear')
PLAIN = {'vllm.model_executor.layers.linear.UnquantizedLinearMethod', OPS + 'linear.AscendUnquantizedLinearMethod'}


def expression(node, names):
    """只识别上游父 forward 的三个子调用、局部变量与投影的第零返回槽。"""
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == 0:
        return ('first', expression(node.value, names))
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        fn = node.func
        if isinstance(fn, ast.Attribute) and ast.unparse(fn.value) == 'self' and fn.attr in ROLES:
            return (fn.attr, expression(node.args[0], names))
    raise ValueError('父 forward 包含未核实的计算')


def assignment(target, value, names):
    if isinstance(target, ast.Name):
        names[target.id] = value
    elif (isinstance(target, ast.Tuple) and len(target.elts) == 2
          and all(isinstance(v, ast.Name) for v in target.elts)):
        names[target.elts[0].id] = ('first', value)
        names.pop(target.elts[1].id, None)
    else:
        raise ValueError('无法解释父 forward 的返回槽')


@lru_cache(maxsize=64)
def parent_source(fn):
    source = textwrap.dedent(inspect.getsource(fn))
    func = ast.parse(source).body[0]
    params = list(inspect.signature(fn).parameters)
    if len(params) != 2:
        raise ValueError('需要单输入的门控 MLP')
    names = {params[1]: 'input'}
    for node in func.body[:-1]:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            raise ValueError('父 forward 不是直接委托的门控 MLP')
        assignment(node.targets[0], expression(node.value, names), names)
    end = func.body[-1]
    expected = ('first', ('down_proj', ('act_fn', ('first', ('gate_up_proj', 'input')))))
    if not isinstance(end, ast.Return) or expression(end.value, names) != expected:
        raise ValueError('无法确认门控 MLP 的前向连接')
    return hashlib.sha256(source.encode()).hexdigest(), params[1]


def projection(layer, kind):
    if type_name(layer) != kind or type_name(layer.quant_method) not in PLAIN:
        raise ValueError('需要受支持的未量化投影')
    if layer.tp_size != 1 or layer.bias is not None or layer.return_bias is not True:
        raise ValueError('需要单卡无偏置、返回偏置槽的投影')
    if str(layer.weight.dtype) != 'torch.bfloat16' or layer.weight.ndim != 2:
        raise ValueError('需要二维 BF16 权重')


def configuration(config):
    fields = ('model_type', 'hidden_act', 'hidden_size', 'intermediate_size', 'num_hidden_layers',
              'num_attention_heads', 'num_key_value_heads', 'head_dim', 'vocab_size')
    return {key: getattr(config, key) for key in fields if getattr(config, key, None) is not None}


def weight_order(projection, root, inner):
    for field in ('output_sizes', 'output_partition_sizes'):
        sizes = getattr(projection, field, None)
        if sizes is not None and list(sizes) != [inner, inner]:
            raise ValueError('实际 gate/up 分区宽度与中间维度不同')
    order = root.packed_modules_mapping['gate_up_proj']
    if list(order) != ['gate_proj', 'up_proj']:
        raise ValueError('融合 gate/up 权重顺序无法核实')
    return list(order)


def describe(module, root, eligible, size):
    if size != 1 or set(module._modules) != set(ROLES):
        return None
    if not type_name(module).startswith('vllm.model_executor.models.'):
        return None
    try:
        for child in module.children():
            if id(child) not in eligible or child.training:
                raise ValueError('子调用含未还原的 hook 或训练状态')
        if getattr(root, 'quant_config', None) or getattr(root.config, 'quantization_config', None):
            raise ValueError('量化模型需要显式的反量化和舍入参考')
        config = configuration(root.config)
        if module.training or config['hidden_act'] != 'silu' or type_name(module.act_fn) != OPS + 'activation.AscendSiluAndMul':
            raise ValueError('需要推理态的融合 SiLU 乘法')
        projection(module.gate_up_proj, PROJECTIONS[0])
        projection(module.down_proj, PROJECTIONS[1])
        order = weight_order(module.gate_up_proj, root, config['intermediate_size'])
        digest, argument = parent_source(type(module).forward)
        return {'format': 'packed-swiglu-v1', 'config': config, 'argument': argument, 'forward_sha256': digest,
                'weight_order': order, 'weight_axis': 0, 'activation_dtype': 'float32',
                'projection_dtype': 'bfloat16', 'child_types': {key: type_name(module._modules[key]) for key in ROLES}}
    except (AttributeError, KeyError, OSError, SyntaxError, TypeError, ValueError) as error:
        return {'unavailable': str(error)}
