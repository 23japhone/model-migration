"""单卡未量化 Qwen3 的基础运算；返回槽位与昇腾模块一致。"""
from ..l0_data import load
from ..l0_modules import scalar


def gated(x):
    import torch
    gate, up = x.float().chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up).to(x.dtype)


def apply_rotary(x, cos, sin, neox, fp32=True):
    import torch
    width = cos.shape[-1] * 2
    if sin.shape != cos.shape or width > x.shape[-1]:
        raise ValueError('旋转缓存形状不匹配')
    part = x[..., :width]
    if fp32:
        part = part.float()
    cos, sin = cos.to(part.dtype).unsqueeze(-2), sin.to(part.dtype).unsqueeze(-2)
    if neox:
        a, b = part.chunk(2, dim=-1)
        rotated = torch.cat((a*cos - b*sin, b*cos + a*sin), dim=-1)
    else:
        a, b = part[..., ::2], part[..., 1::2]
        rotated = torch.stack((a*cos - b*sin, b*cos + a*sin), dim=-1).flatten(-2)
    return torch.cat((rotated.to(x.dtype), x[..., width:]), dim=-1)


class Leaf:
    def __init__(self, row, torch):
        self.row = row
        self.hint = row['reference_hint']
        self.torch = torch

    def weight(self):
        weight = load(self.row['parameters']['weight'], self.torch).tensor
        if weight.dtype != self.torch.bfloat16:
            raise ValueError('Qwen3 权重必须为 BF16')
        return weight

    def embedding(self, input_):
        return self.torch.nn.functional.embedding(input_.long(), self.weight())

    def linear(self, input_):
        return self.torch.nn.functional.linear(input_, self.weight()), None

    def rms(self, x, residual=None):
        vals = x.float()
        if residual is not None:
            if x.shape != residual.shape or x.dtype != residual.dtype:
                raise ValueError('残差与输入不匹配')
            vals = (x + residual).float()  # 融合 AddRmsNorm 用 BF16 的残差和作归一化输入。
        normalized = vals * self.torch.rsqrt(vals.square().mean(-1, keepdim=True) + scalar(self.hint['eps']))
        y = normalized.to(x.dtype) * self.weight()
        return y if residual is None else (y, vals.to(x.dtype))

    def rotary(self, positions, query, key):
        cache = load(self.row['buffers']['cos_sin_cache'], self.torch).tensor
        if positions.ndim != 1 or cache.shape[-1] != self.hint['rotary_dim']:
            raise ValueError('实际 RoPE 的位置或缓存无效')
        cos, sin = cache.index_select(0, positions.long()).chunk(2, dim=-1)
        def rotate(x):
            heads = x.reshape(len(positions), -1, self.hint['head_size'])
            return apply_rotary(heads, cos, sin, self.hint['neox']).reshape_as(x)
        return rotate(query), rotate(key)

    def auxiliary(self, x, cos, sin):
        return apply_rotary(x, cos, sin, self.hint['neox'], self.hint['fp32'])

    def logits(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        if lm_head['module_type'] != 'vllm_ascend.ops.vocab_parallel_embedding.AscendParallelLMHead':
            raise ValueError('无效的 Qwen3 输出头引用')
        weight = lm_head['weight']
        if weight.dtype != self.torch.bfloat16 or weight.ndim != 2 or not 0 < self.hint['vocab'] <= len(weight):
            raise ValueError('输出头权重与词表维度或 BF16 配置不符')
        dtype = {None: hidden_states.dtype, 'torch.float32': self.torch.float32,
                 'torch.bfloat16': self.torch.bfloat16}[self.hint['head_dtype']]
        bias = None if embedding_bias is None else embedding_bias.to(dtype)
        logits = self.torch.nn.functional.linear(hidden_states.to(dtype), weight.to(dtype), bias)
        if not skip_gather:
            logits = logits[..., :self.hint['vocab']]
        cap = self.hint['soft_cap']
        if cap is not None:
            cap = scalar(cap)
            logits = (logits / cap).tanh() * cap
        return logits * scalar(self.hint['scale'])
