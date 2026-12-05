"""从图边界实物选择有明确语义的 CPU 参考，保留未知融合调用为缺口。"""
from ..l0_data import arguments, operands
from ..l0_modules import rms_equivalent
from ..l0_parallel import Contribution
from .references import state


def module(row,torch):
    h = row['reference_hint']
    if h['kind'] == 'graph.state':
        args,_ = arguments(row,torch)
        return state(h['operator'],args,row['valid_tokens'],torch), 'graph_state_cpu_reference'
    args,kwargs,weights = operands(row,torch)
    if h['kind'] == 'graph.rms':
        if h.get('unit_offset'):
            weights = {**weights,'weight':1.0+weights['weight']}
        return rms_equivalent(h,weights,torch,*args,**kwargs),'graph_rms_cpu_reference'
    raise ValueError('未知图模块 CPU 参考')


def linear(row,size,torch):
    h = row['reference_hint']
    if (h['tp_rank'],h['tp_size'])!=(row['rank'],size):
        raise ValueError('实际线性层分片与目标 rank 不同')
    args,kwargs,weights = operands(row,torch)
    x, = args or tuple(kwargs.values())
    weight,bias = weights['weight'],weights.get('bias')
    if h['row_parallel'] and not h['input_is_parallel'] and size>1:
        x = x.narrow(-1,row['rank']*weight.shape[1],weight.shape[1])
    fused_bias = None if h['skip_bias_add'] or (h['row_parallel'] and row['rank']) else bias
    value = torch.nn.functional.linear(x,weight,fused_bias)
    collective = None
    if size>1:
        collective = 'all_reduce' if h['reduce_results'] else 'all_gather' if h['gather_output'] else None
    return Contribution(value,bias if h['skip_bias_add'] else None,
                        {k:v for k,v in h.items() if k!='tp_rank'},collective)


ATEN = {'aten.mm.default','aten.bmm.default','aten.addmm.default','aten.linear.default','aten.mul.Tensor',
        'aten.add.Tensor','aten.rsqrt.default','aten.mean.dim','aten.native_layer_norm.default'}


def add_rms_bias(torch,x1,x2,gamma,beta=None,epsilon=1e-6):
    y,inv,total = api('npu.npu_add_rms_norm.default',(x1,x2,gamma,epsilon),{},x1.size(0),torch)
    return (y if beta is None else y+beta),inv,total


def gemma_rms(torch,x,gamma,epsilon=1e-6):
    return api('npu.npu_rms_norm.default',(x,1+gamma,epsilon),{},x.size(0),torch)


def api(name,args,kwargs,count,torch):
    if name == 'vllm.unquantized_gemm.default':
        return torch.nn.functional.linear(*args,**kwargs)
    if name == 'vllm.maybe_chunk_residual.default':
        x,residual = args
        if x.size(0)!=residual.size(0):
            raise ValueError('residual 分片缺少实测 pad_size 与 TP rank')
        return residual
    if name in ATEN:
        _,op,overload = name.split('.')
        return getattr(getattr(torch.ops.aten,op),overload)(*args,**kwargs)
    if name.startswith('ascend.'):
        return state(name,args,count,torch)
    if name == '_C_ascend.npu_add_rms_norm_bias.default':
        return add_rms_bias(torch,*args,**kwargs)
    if name == '_C_ascend.npu_gemma_rms_norm.default':
        return gemma_rms(torch,*args,**kwargs)
    if name in ('npu.npu_rms_norm.default','npu.npu_add_rms_norm.default'):
        if kwargs:
            raise ValueError('NPU RMSNorm 位置参数或 epsilon 未核实')
        addition = 'add_rms' in name
        if addition:
            x,residual,weight,*epsilon = args
            x_fp = x.float()+residual.float()
        else:
            x,weight,*epsilon = args
            x_fp = x.float()
        if len(epsilon)!=1:
            raise ValueError('原调用缺少明确的 epsilon')
        inverse = torch.rsqrt(x_fp.square().mean(-1,keepdim=True)+float(epsilon[0]))
        y = (x_fp*inverse*weight.float()).to(x.dtype)
        return (y,inverse,x_fp.to(x.dtype)) if addition else (y,inverse)
    raise ValueError('该融合 API 缺少已核实的 CPU 实现')
