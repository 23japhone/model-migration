"""小尺寸单卡 CPU worker。模块使用现场类身份，前向用拆开投影的 PyTorch 公式。"""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import os
from collections import Counter, defaultdict

import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(next((REPO / 'skills').rglob('verify-agent/SKILL.md')).parent / 'scripts'))

from verification.runtime.capture.adapters.diagnostic.gate import ModuleGate
from verification.runtime.capture.diagnostic.seal import rank_rows

MODEL = 'vllm.model_executor.models.qwen3'
OPS = 'vllm_ascend.ops.'
METHOD = type('UnquantizedLinearMethod', (), {'__module__': 'vllm.model_executor.layers.linear'})
CFG = SimpleNamespace(model_type='qwen3', hidden_act='silu', tie_word_embeddings=False,
                      hidden_size=40, num_attention_heads=10, num_key_value_heads=2,
                      head_dim=4, intermediate_size=32, vocab_size=64, num_hidden_layers=2)


def origin(package):
    def register(cls):
        cls.__module__ = package
        return cls
    return register


def weight(*shape):
    return nn.Parameter((torch.randn(shape)*0.12).bfloat16(), requires_grad=False)


class Projection(nn.Module):
    def __init__(self, width, parts):
        super().__init__()
        self.parts = parts
        self.weight = weight(sum(parts), width)
        self.bias = None
        self.tp_size, self.return_bias, self.quant_method = 1, True, METHOD()

    def forward(self, x):
        # 每个 HF 权重独立投影，然后按实际 vLLM 输出接口打包。
        values = [F.linear(x, w) for w in self.weight.split(self.parts)]
        return torch.cat(values, dim=-1), None


@origin(OPS+'linear')
class AscendQKVParallelLinear(Projection):
    pass


@origin(OPS+'linear')
class AscendRowParallelLinear(Projection):
    pass


@origin(OPS+'linear')
class AscendMergedColumnParallelLinear(Projection):
    pass


@origin(OPS+'layernorm')
class AscendRMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter((0.8 + 0.4*torch.rand(width)).bfloat16())
        self.variance_epsilon = 1e-6

    def forward(self, x, residual=None):
        combined = x.float() if residual is None else (x.float()+residual.float()).to(x.dtype).float()
        y = F.rms_norm(combined, self.weight.shape, eps=self.variance_epsilon).to(x.dtype)*self.weight
        return y if residual is None else (y, combined.to(x.dtype))


@origin(OPS+'rotary_embedding')
class AscendRotaryEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.rotary_dim = self.head_size = 4
        self.is_neox_style = True
        phase = torch.outer(torch.arange(16), torch.tensor([1., 0.01]))
        self.register_buffer('cos_sin_cache', torch.cat((phase.cos(), phase.sin()), dim=-1).bfloat16())

    def forward(self, positions, q, k):
        cos, sin = self.cos_sin_cache[positions].float().chunk(2, -1)
        def rotate(x):
            heads = x.float().view(len(x), -1, 4)
            a, b = heads.chunk(2, -1)
            half = torch.cat((-b, a), -1)
            return (heads*cos.repeat(1, 2)[:, None] + half*sin.repeat(1, 2)[:, None]).reshape_as(x).to(x.dtype)
        return rotate(q), rotate(k)


@origin('vllm.model_executor.layers.attention.attention')
class Attention(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer_name = f'model.layers.{index}.self_attn.attn'
        self.num_kv_heads, self.head_size = 2, 4
        self.impl = SimpleNamespace(scale=0.5, use_bnsd_kv_cache=False)
        self.kv_cache = torch.randn(2, 3, 2, 2, 4).bfloat16()

    def forward(self, q, k, v):
        hist = self.history
        # 独立 oracle：按逻辑位置逐行计算，每个查询头直接选自己的 KV 头。
        keys, values = [torch.cat((prior, cur.reshape(-1, 2, 4))) for prior, cur in zip(hist, (k,v))]
        query = q.reshape(-1, 10, 4).float()
        result = torch.empty_like(query)
        for i in range(len(q)):
            stop = len(hist[0])+i+1
            for head in range(10):
                kh = head//5
                scores = keys[:stop, kh].float() @ query[i, head] * 0.5
                result[i, head] = scores.softmax(0) @ values[:stop, kh].float()
        return result.reshape_as(q).to(q.dtype)


@origin(MODEL)
class Qwen3Attention(nn.Module):
    def __init__(self, index, rotary):
        super().__init__()
        self.qkv_proj = AscendQKVParallelLinear(40, [40,8,8])
        self.q_norm, self.k_norm = AscendRMSNorm(4), AscendRMSNorm(4)
        self.rotary_emb, self.attn = rotary, Attention(index)
        self.o_proj = AscendRowParallelLinear(40, [40])

    def forward(self, positions, hidden_states):
        packed, _ = self.qkv_proj(hidden_states)
        q, k, v = packed.split([40,8,8], -1)
        q = self.q_norm(q.view(-1,10,4)).reshape_as(q)
        k = self.k_norm(k.view(-1,2,4)).reshape_as(k)
        q, k = self.rotary_emb(positions, q, k)
        return self.o_proj(self.attn(q, k, v))[0]


@origin(OPS+'activation')
class AscendSiluAndMul(nn.Module):
    def forward(self, x):
        a, b = x.float().chunk(2, -1)
        return (a*a.sigmoid()*b).to(x.dtype)


@origin('vllm.model_executor.models.qwen2')
class Qwen2MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = AscendMergedColumnParallelLinear(40, [32,32])
        self.act_fn = AscendSiluAndMul()
        self.down_proj = AscendRowParallelLinear(32, [40])

    def forward(self, x):
        packed, _ = self.gate_up_proj(x)
        return self.down_proj(self.act_fn(packed))[0]


@origin(MODEL)
class Qwen3DecoderLayer(nn.Module):
    def __init__(self, index, rotary):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = AscendRMSNorm(40), AscendRMSNorm(40)
        self.self_attn, self.mlp = Qwen3Attention(index, rotary), Qwen2MLP()

    def forward(self, pos, x, residual):
        if residual is None:
            residual, x = x, self.input_layernorm(x)
        else:
            x, residual = self.input_layernorm(x, residual)
        x = self.self_attn(pos, x)
        x, residual = self.post_attention_layernorm(x, residual)
        return self.mlp(x), residual


@origin(OPS+'vocab_parallel_embedding')
class AscendVocabParallelEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = weight(64, 40)
        self.tp_size, self.quant_method = 1, METHOD()

    def forward(self, ids):
        return self.weight[ids.long()]


@origin(OPS+'vocab_parallel_embedding')
class AscendParallelLMHead(AscendVocabParallelEmbedding):
    pass


@origin(OPS+'vocab_parallel_embedding')
class AscendLogitsProcessor(nn.Module):
    org_vocab_size, scale, soft_cap, head_dtype, logits_as_input = 64, 1., None, None, False

    def forward(self, head, x):
        return F.linear(x, head.weight)


@origin(MODEL)
class Qwen3Model(nn.Module):
    def __init__(self, layers):
        super().__init__()
        rotary = AscendRotaryEmbedding()
        self.embed_tokens = AscendVocabParallelEmbedding()
        self.layers = nn.ModuleList([Qwen3DecoderLayer(i, rotary) for i in range(layers)])
        self.norm = AscendRMSNorm(40)

    def forward(self, ids, pos, intermediate_tensors=None, inputs_embeds=None):
        x, residual = self.embed_tokens(ids), None
        for layer in self.layers:
            x, residual = layer(pos, x, residual)
        return self.norm(x, residual)[0]


@origin(MODEL)
class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {'gate_up_proj': ['gate_proj', 'up_proj']}

    def __init__(self, layers=2):
        super().__init__()
        self.config = SimpleNamespace(**{**vars(CFG), 'num_hidden_layers': layers})
        self.model = Qwen3Model(layers)
        self.lm_head, self.logits_processor = AscendParallelLMHead(), AscendLogitsProcessor()

    def forward(self, ids, positions):
        return self.model(ids, positions)


def captured(directory, start, count, *, input_ids=None, wrong_slot=False, layers=2, observe_root=True):
    torch.manual_seed(739)
    root = Qwen3ForCausalLM(layers).eval()
    pos = list(range(start, start + count))
    blocks = [2, 0, 1]
    addresses = [2*b+d for b in blocks for d in (0, 1)]
    meta = SimpleNamespace(seq_lens=torch.tensor([start+count]), block_tables=torch.tensor([blocks]),
                           slot_mapping=torch.tensor(addresses[start:start+count]), num_actual_tokens=count, causal=True)
    modules = {}
    for layer in root.model.layers:
        attn = layer.self_attn.attn
        modules[attn.layer_name] = attn
        attn.history = tuple(buf.flatten(0,1)[addresses[:start]] for buf in attn.kv_cache)
    gate = ModuleGate({'level':'L0','targets':[]}, directory, 0, root, positions=pos)
    def noop(*args):
        pass
    collector = SimpleNamespace(should_collect=noop, module_processor=SimpleNamespace(),
                                forward_input_data_collect=noop, forward_output_data_collect=noop)
    counts, active = Counter(), defaultdict(list)
    def pre(path):
        def begin(module, args, kwargs):
            name = f'Module.{path}.{type(module).__name__}.forward.{counts[path]}'
            counts[path] += 1
            active[path].append(name)
            collector.forward_input_data_collect(name, module, os.getpid(), SimpleNamespace(args=args, kwargs=kwargs))
        return begin
    def post(path):
        def end(module, args, output):
            collector.forward_output_data_collect(active[path].pop(), module, os.getpid(), SimpleNamespace(output=output))
        return end
    slots = {name: meta.slot_mapping.clone() for name in modules}
    if wrong_slot:
        slots[next(iter(slots))][0] += 1
    ctx = SimpleNamespace(no_compile_layers=modules, attn_metadata=dict.fromkeys(modules, meta), slot_mapping=slots)
    forward_context = SimpleNamespace(get_forward_context=lambda: ctx)
    with ExitStack() as stack, patch.dict(sys.modules, {'vllm.forward_context': forward_context}):
        stack.enter_context(gate.intercept(collector))
        if observe_root:
            gate.qwen.wrap_root(stack, gate)
        for path, module in root.named_modules():
            if path:
                stack.callback(module.register_forward_pre_hook(pre(path), with_kwargs=True).remove)
                stack.callback(module.register_forward_hook(post(path)).remove)
        with torch.inference_mode():
            x = root(torch.tensor(pos if input_ids is None else input_ids, dtype=torch.int32), torch.tensor(pos))
            root.logits_processor(root.lm_head, x[-1:])
    frame = {'tensors':gate.rows,'tensor_errors':gate.errors,'rank':0,'forward_id':'worker-target'}
    return rank_rows(directory, frame, None, {'level':'L0','targets':[]})
