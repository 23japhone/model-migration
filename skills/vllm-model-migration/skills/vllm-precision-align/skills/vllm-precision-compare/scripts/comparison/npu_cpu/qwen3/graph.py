"""以 worker 的动态调用树查找权重和上下文，用父输入独立执行组合模块。"""
from collections import defaultdict

from ..l0_data import arguments
from ..upstream.mlp import Replay as PackedMLP
from .attention import from_capture
from .leaves import Leaf, gated

MODEL = 'vllm.model_executor.models.qwen3.'
OPS = 'vllm_ascend.ops.'
TYPES = {
    MODEL + 'Qwen3ForCausalLM': 'root', MODEL + 'Qwen3Model': 'model',
    MODEL + 'Qwen3Attention': 'self_attention', MODEL + 'Qwen3DecoderLayer': 'decoder',
    'vllm.model_executor.models.qwen2.Qwen2MLP': 'mlp',
    'vllm.model_executor.layers.attention.attention.Attention': 'attention',
    OPS+'linear.AscendQKVParallelLinear': 'qkv', OPS+'linear.AscendMergedColumnParallelLinear': 'gate_up',
    OPS+'linear.AscendRowParallelLinear': 'row', OPS+'layernorm.AscendRMSNorm': 'rms',
    OPS+'activation.AscendSiluAndMul': 'gated', OPS+'rotary_embedding.AscendRotaryEmbedding': 'rotary',
    OPS+'rotary_embedding.AscendApplyRotaryEmb': 'auxiliary',
    OPS+'vocab_parallel_embedding.AscendVocabParallelEmbedding': 'embedding',
    OPS+'vocab_parallel_embedding.AscendLogitsProcessor': 'logits'}
LEAVES = {'qkv': 'linear', 'row': 'linear', 'gate_up': 'linear', 'rms': 'rms', 'rotary': 'rotary',
          'embedding': 'embedding', 'auxiliary': 'auxiliary', 'logits': 'logits'}


class Replay:
    def __init__(self, capture, size, torch, packed_forward=None):
        self.torch = torch
        self.size = size
        self.end = len(capture.get('prefix_token_ids', []))
        self.packed_forward = packed_forward or PackedMLP(capture, size, torch).compute
        self.children = defaultdict(list)
        for row in capture['modules']:
            if not isinstance(row, dict) or not isinstance(row.get('forward_id'), str) or type(row.get('rank')) is not int:
                continue
            link = row.get('qwen3_call')
            if isinstance(link, dict) and type(link.get('parent')) is int and isinstance(link.get('role'), str):
                key = (row.get('forward_id'), row.get('rank'), link['parent'], link['role'])
                self.children[key].append(row)

    def forward(self, row):
        args, kwargs = arguments(row, self.torch)
        return self.compute(row, *args, **kwargs), 'qwen3_same_input_cpu_v1'

    def compute(self, row, *args, **kwargs):
        if self.size != 1 or row['reference_hint']['kind'] != 'qwen3.v1' or row['training'] is not False:
            raise ValueError('缺少单卡推理态的 Qwen3 参考')
        kind = TYPES[row['module_type']]
        if kind in LEAVES:
            return getattr(Leaf(row, self.torch), LEAVES[kind])(*args, **kwargs)
        if kind == 'gated':
            return gated(*args, **kwargs)
        if kind == 'attention':
            return from_capture(row, self.torch, self.end, *args, **kwargs)
        return getattr(Block(self, row), kind)(*args, **kwargs)


class Block:
    def __init__(self, graph, row):
        self.graph = graph
        self.row = row
        self.cfg = row['reference_hint']['config']

    def call(self, role, kind, *args):
        key = (self.row['forward_id'], self.row['rank'], self.row['ordinal'], role)
        children = self.graph.children[key]
        if len(children) != 1:
            raise ValueError('缺少唯一的子调用 ' + role)
        child, = children
        if not self.row['ordinal'] < child['ordinal'] <= self.row['last_ordinal']:
            raise ValueError('子调用顺序越过父调用边界 ' + role)
        if kind == 'mlp' and 'upstream_mlp' in child:
            actual = child['upstream_mlp'].get('config', {})
            if any(actual.get(key) != value for key, value in self.cfg.items()):
                raise ValueError('MLP 现场配置与父解码器不同')
            return self.graph.packed_forward(child, *args)[0]
        if TYPES.get(child['module_type']) != kind or child['reference_hint'].get('config') != self.cfg:
            raise ValueError('子模块类型或配置不符 ' + role)
        return self.graph.compute(child, *args)

    def root(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        return self.call('model', 'model', input_ids, positions, intermediate_tensors, inputs_embeds)

    def model(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None:
            raise ValueError('Qwen3 单卡不接收流水线中间状态')
        x = self.call('embed_tokens', 'embedding', input_ids) if inputs_embeds is None else inputs_embeds
        residual = None
        for i in range(self.cfg['num_hidden_layers']):
            x, residual = self.call('layers.'+str(i), 'decoder', positions, x, residual)
        output, _ = self.call('norm', 'rms', x, residual)
        return output

    def decoder(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            x = self.call('input_layernorm', 'rms', hidden_states)
        else:
            x, residual = self.call('input_layernorm', 'rms', hidden_states, residual)
        x = self.call('self_attn', 'self_attention', positions, x)
        x, residual = self.call('post_attention_layernorm', 'rms', x, residual)
        return self.call('mlp', 'mlp', x), residual

    def self_attention(self, positions, hidden_states):
        qkv, _ = self.call('qkv_proj', 'qkv', hidden_states)
        dim = self.cfg['head_dim']
        q_size = dim * self.cfg['num_attention_heads']
        kv_size = dim * self.cfg['num_key_value_heads']
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = self.call('q_norm', 'rms', q.reshape(len(q), -1, dim)).reshape_as(q)
        k = self.call('k_norm', 'rms', k.reshape(len(k), -1, dim)).reshape_as(k)
        q, k = self.call('rotary_emb', 'rotary', positions, q, k)
        y = self.call('attn', 'attention', q, k, v)
        output, _ = self.call('o_proj', 'row', y)
        return output

    def mlp(self, x):
        merged, _ = self.call('gate_up_proj', 'gate_up', x)
        activated = self.call('act_fn', 'gated', merged)
        output, _ = self.call('down_proj', 'row', activated)
        return output
