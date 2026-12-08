"""按真实执行类识别线性、归一化及 rank 本地权重语义。"""
from ...diagnostic.reference import hint, type_name
from ...diagnostic.w8a8 import scheme_mode

LINEAR = 'vllm_ascend.ops.linear.'
METHODS = {'vllm.model_executor.layers.linear.UnquantizedLinearMethod', LINEAR + 'AscendUnquantizedLinearMethod'}
DENSE = {LINEAR + name for name in ('AscendRowParallelLinear','AscendColumnParallelLinear',
         'AscendMergedColumnParallelLinear','AscendQKVParallelLinear','AscendReplicatedLinear')}
NORMS = {'vllm.model_executor.layers.layernorm.RMSNorm', 'vllm_ascend.ops.layernorm.AscendRMSNorm','vllm_ascend.ops.layernorm.AscendGemmaRMSNorm'}


def describe(module, *, capture_w8a8=True):
    import torch
    cls = type_name(module)
    if type(module) in (torch.nn.Linear, torch.nn.LayerNorm, torch.nn.RMSNorm):
        return hint(module, {id(module)})
    if cls in NORMS and getattr(module,'weight',None) is not None and getattr(module,'bias',None) is None:
        return {'kind':'graph.rms','unit_offset':cls.endswith('GemmaRMSNorm'), 'hidden_size':module.weight.numel(), 'has_weight':True,
                'variance_size_override':getattr(module,'variance_size_override',None),
                'variance_epsilon':module.variance_epsilon}
    if cls in DENSE:
        return ascend_linear(module, cls, capture_w8a8)
    if cls.startswith('vllm.model_executor.layers.linear.'):
        value = hint(module, {id(module)})
        if value['kind'] in ('vllm.ColumnParallelLinear','vllm.RowParallelLinear'):
            return value
    return None


def ascend_linear(module, cls, capture_w8a8):
    mode = scheme_mode(module) if capture_w8a8 else None
    if mode is not None:
        return {'kind':'w8a8.linear','mode':mode}
    if type_name(module.quant_method) in METHODS:
        row_parallel = cls.endswith('.AscendRowParallelLinear')
        return {'kind':'graph.linear', 'row_parallel':row_parallel, 'tp_rank':module.tp_rank,
                'tp_size':module.tp_size, 'skip_bias_add':module.skip_bias_add, 'return_bias':module.return_bias,
                'input_is_parallel':getattr(module,'input_is_parallel',True),
                'reduce_results':row_parallel and module.reduce_results,
                'gather_output':getattr(module,'gather_output',False)}
    return None
