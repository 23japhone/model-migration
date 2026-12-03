"""从已核对的原生模块类型和现场属性提取 CPU 重放描述。"""
import sys

from ..alignment.linear_inventory import standard_linear


def type_name(module):
    cls = type(module)
    return cls.__module__ + '.' + cls.__qualname__


def ordinary_forward(module):
    hooks = ('_forward_hooks','_forward_pre_hooks','_backward_hooks','_backward_pre_hooks')
    global_hooks = sys.modules.get('torch.nn.modules.module')
    return ('forward' not in vars(module) and all(not getattr(module,k,{}) for k in hooks)
            and all(not getattr(global_hooks,'_global'+k,{}) for k in hooks))


def attributes(module, keys):
    return {key:getattr(module, key) for key in keys.split()}


def activation(module, nn):
    fields = {'Identity':'','ReLU':'inplace','LeakyReLU':'negative_slope inplace','SiLU':'inplace',
              'GELU':'approximate','Sigmoid':'','Tanh':'','Softmax':'dim','Dropout':'p inplace'}
    name = type(module).__name__
    if name in fields and type(module) is getattr(nn, name):
        return {'kind':'torch.nn.'+name, **attributes(module,fields[name])}
    return None


def sequential(module, eligible):
    children = []
    members = [id(child) for _,child in module.named_modules(remove_duplicate=False)]
    weights = [p.untyped_storage().data_ptr() for _,p in module.named_parameters(remove_duplicate=False) if p.numel()]
    if len(set(members)) != len(members) or len(set(weights)) != len(weights):
        return {'kind':'unresolved'}
    for name, child in module._modules.items():
        child_hint = hint(child, eligible)
        if child_hint['kind'] == 'unresolved':
            return {'kind':'unresolved'}
        children.append({'name':name, 'module_type':type_name(child), 'training':child.training, 'reference_hint':child_hint})
    return {'kind':'torch.nn.Sequential','children':children}


def hint(module, eligible):
    import torch
    unknown = {'kind':'unresolved'}
    if id(module) not in eligible:
        return unknown
    cls = type(module)
    if cls is torch.nn.Sequential:
        return sequential(module, eligible)
    simple = activation(module, torch.nn)
    if simple is not None:
        return simple
    if cls is torch.nn.Linear:
        return {'kind':'torch.nn.Linear','has_bias':module.bias is not None}
    if cls in (torch.nn.LayerNorm, getattr(torch.nn,'RMSNorm',None)):
        info = {'kind':'torch.nn.'+cls.__name__, 'normalized_shape':list(module.normalized_shape),
                'eps':module.eps, 'elementwise_affine':module.elementwise_affine}
        if cls is torch.nn.LayerNorm:
            info['has_bias'] = module.bias is not None
        return info
    if cls is torch.nn.Embedding:
        return {'kind':'torch.nn.Embedding', **attributes(module,'padding_idx max_norm norm_type scale_grad_by_freq sparse')}
    if type_name(module) == 'vllm.model_executor.layers.layernorm.RMSNorm':
        if any(getattr(module, k, module.has_weight) != module.has_weight for k in ('pass_weight','pass_weight_add')):
            return unknown
        return {'kind':'vllm.RMSNorm', **attributes(module,'hidden_size variance_epsilon variance_size_override'),
                'has_weight':getattr(module, 'has_weight')}
    kind = standard_linear(module)
    if kind in ('ColumnParallelLinear','RowParallelLinear'):
        extra = 'gather_output' if kind == 'ColumnParallelLinear' else 'input_is_parallel reduce_results'
        return {'kind':'vllm.'+kind, 'has_bias':module.bias is not None, 'quant_method':type_name(module.quant_method),
                **attributes(module, 'tp_rank tp_size input_size output_size skip_bias_add return_bias '+extra)}
    from .torch_layer import describe
    return describe(module, torch) or unknown
