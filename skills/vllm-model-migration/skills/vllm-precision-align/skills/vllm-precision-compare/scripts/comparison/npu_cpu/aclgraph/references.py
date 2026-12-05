"""按实际 rank 的算子操作数重算 K/V 写入、GDN 卷积和递归状态。"""
import math


def kv_write(args, torch, count):
    k,v,slots,capacity = args
    if k.shape != v.shape or k.ndim != 3 or min(k.size(0),slots.numel()) < count:
        raise ValueError('K/V 写入形状或有效行不符')
    used = slots.reshape(-1)[:count].tolist()
    if len(set(used)) != count or min(used) < 0 or max(used) >= capacity:
        raise ValueError('有效 K/V 槽位重复或越界')
    return k[:count], v[:count]


def state_row(row, capacity):
    if row.numel()!=1 or not 0<=int(row.item())<capacity:
        raise ValueError('GDN 实际状态行越界')


def convolution(args, torch, count):
    x,weight,bias,before,row,capacity,initial,activation = args
    state_row(row,capacity)
    if x.ndim!=2 or weight.ndim!=2 or before.ndim!=2 or min(x.shape[0],count)!=count:
        raise ValueError('GDN 卷积输入、状态或权重布局无效')
    kernel, width = weight.shape
    if before.shape != (kernel-1,width) or x.shape[1]!=width or activation not in (0,1):
        raise ValueError('当前卷积参考需要 [K-1,D] 状态和 [K,D] 权重')
    history = before if bool(initial.item()) else torch.zeros_like(before)
    sequence = torch.cat((history, x[:count]))
    windows = sequence.unfold(0,kernel,1).transpose(1,2)
    out = (windows.float()*weight.float()).sum(dim=1)
    if bias is not None:
        out = out + bias.float()
    if activation:
        out = torch.nn.functional.silu(out)
    return out.to(x.dtype),sequence[count:]


def recurrence(args, torch, count):
    q,k,v,g,beta,physical,scale,normalize,row,capacity,lengths = args
    state_row(row,capacity)
    if lengths.reshape(-1)[:2].tolist() != [0,count] or min(q.shape[0],k.shape[0],v.shape[0]) < count:
        raise ValueError('递归计算缺少当前请求的完整分段长度')
    if q.shape!=k.shape or q.ndim!=3 or v.ndim!=3 or v.shape[1]%q.shape[1] or not math.isfinite(scale):
        raise ValueError('不支持的 Query/Key/Value 头或缩放')
    heads = v.shape[1]
    k,q = k[:count].float(),q[:count].float()
    if normalize:
        k = k * torch.rsqrt(k.square().sum(-1,keepdim=True)+1.e-6)
        q = q * torch.rsqrt(q.square().sum(-1,keepdim=True)+1.e-6)
    repeats = heads // k.shape[1]
    k,q = k.repeat_interleave(repeats,dim=1), q.repeat_interleave(repeats,dim=1)
    state = physical.transpose(-1,-2).float()
    if state.shape != (heads,k.shape[-1],v.shape[-1]) or g.shape[1:]!=(heads,) or beta.shape[1:]!=(heads,):
        raise ValueError('递归缓存、衰减或更新门形状不同')
    result = []
    for i in range(count):
        key = k[i].unsqueeze(-1)
        state = state * g[i].float().exp()[:,None,None]
        delta = (v[i].float()-(key*state).sum(dim=1))*beta[i].float().unsqueeze(-1)
        state = state + key*delta.unsqueeze(1)
        result.append((q[i].unsqueeze(-1)*state).sum(dim=1)*float(scale))
    return torch.stack(result).to(v.dtype),state.transpose(-1,-2).to(physical.dtype)


def attention(args,torch,count):
    query,key,value,scale = args
    if query.ndim != 3 or key.shape != value.shape or key.ndim != 3 or query.shape[0]!=count:
        raise ValueError('标准注意力需要 TND 布局的有效 Q 和完整历史 K/V')
    if query.shape[1]%key.shape[1] or key.shape[0]<count or query.shape[2]!=key.shape[2]:
        raise ValueError('标准因果注意力的头分组或历史长度不符')
    repeats = query.shape[1]//key.shape[1]
    keys,vals = (v.repeat_interleave(repeats,dim=1).transpose(0,1).float() for v in (key,value))
    scores = query.transpose(0,1).float().matmul(keys.transpose(-1,-2))*float(scale)
    future = torch.ones((count,key.shape[0]),dtype=torch.bool).triu(key.shape[0]-count+1)
    out = scores.masked_fill(future,float('-inf')).softmax(-1).matmul(vals)
    return out.transpose(0,1).to(query.dtype)


def state(op,args,count,torch):
    if op == 'ascend.gdn_chunk':
        result,final = recurrence(args[:-1],torch,count)
        dtype = {'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16}[args[-1]]
        physical = final.to(dtype)
        return result,physical,physical
    function = {'ascend.attention_backend':attention, 'ascend.kv_write':kv_write, 'ascend.gdn_conv':convolution,
                'ascend.gdn_recurrent':recurrence}[op]
    return function(args,torch,count)
