"""仅为受支持的实际 Qwen3 执行类和现场属性签发 CPU 参考。"""
from ..reference import type_name

BASE = 'vllm.model_executor.'
ASCEND = 'vllm_ascend.ops.'
MODEL = BASE + 'models.qwen3.'
ROOT = MODEL + 'Qwen3ForCausalLM'
HEAD = ASCEND + 'vocab_parallel_embedding.AscendParallelLMHead'
LOGITS = ASCEND + 'vocab_parallel_embedding.AscendLogitsProcessor'
ATTENTION = BASE + 'layers.attention.attention.Attention'
LINEARS = {ASCEND + 'linear.' + name for name in (
    'AscendRowParallelLinear', 'AscendQKVParallelLinear', 'AscendMergedColumnParallelLinear')}
METHODS = {BASE + 'layers.linear.UnquantizedLinearMethod', ASCEND + 'linear.AscendUnquantizedLinearMethod',
           BASE + 'layers.vocab_parallel_embedding.UnquantizedEmbeddingMethod'}


def supported_decoder(cfg):
    return (getattr(cfg, 'model_type', None) == 'qwen3' and getattr(cfg, 'hidden_act', None) == 'silu'
            and not getattr(cfg, 'tie_word_embeddings', True) and not getattr(cfg, 'quantization_config', None)
            and not getattr(cfg, 'use_sliding_window', False) and not getattr(cfg, 'attention_bias', False))


def model_config(model, plan):
    size = plan.get('topology', {}).get('npu', {}).get('tp_size', 1)
    if type_name(model) != ROOT or size != 1 or 'ranks' in plan or model.training:
        return None
    cfg = getattr(model, 'config', None)
    if not supported_decoder(cfg) or getattr(model, 'quant_config', None):
        return None
    config = {k: getattr(cfg, k, None) for k in ('hidden_size', 'intermediate_size', 'num_attention_heads',
              'num_key_value_heads', 'head_dim', 'num_hidden_layers', 'vocab_size')}
    embedding = getattr(getattr(model, 'model', None), 'embed_tokens', None)
    weight = getattr(embedding, 'weight', None)
    if str(getattr(weight, 'dtype', None)) != 'torch.bfloat16' or any(type(v) is not int or v <= 0 for v in config.values()):
        return None
    return config


def plain_weight(module):
    if (type_name(module.quant_method) not in METHODS or module.tp_size != 1
            or str(module.weight.dtype) != 'torch.bfloat16' or module.weight.ndim != 2):
        raise ValueError('Qwen3 重算需要单卡、未量化的 BF16 线性或词表权重')


def projection(module):
    plain_weight(module)
    if module.bias is not None or not module.return_bias:
        raise ValueError('Qwen3 投影需要无偏置且返回输出与偏置槽')
    return {}


def vocabulary(module):
    plain_weight(module)
    if getattr(module, 'token_exchange_group', None) is not None:
        raise ValueError('词表跨组交换不在单卡参考范围内')
    return {}


def rms(module):
    if getattr(module, 'bias', None) is not None or getattr(module, 'variance_size_override', None) is not None:
        raise ValueError('额外 norm 偏置或部分方差需要专用参考')
    return {'eps': module.variance_epsilon}


def rotary(module):
    return {'rotary_dim': module.rotary_dim, 'head_size': module.head_size, 'neox': module.is_neox_style}


def auxiliary(module):
    return {'neox': module.is_neox_style, 'fp32': module.enable_fp32_compute}


def attention(module):
    impl = module.impl
    if (getattr(impl, 'sliding_window', None) not in (None, -1) or getattr(impl, 'alibi_slopes', None) is not None
            or getattr(impl, 'logits_soft_cap', None) not in (None, 0)
            or getattr(module, 'kv_sharing_target_layer_name', None) is not None):
        raise ValueError('仅支持 Qwen3 的标准全长因果注意力')
    return {'scale': impl.scale}


def logits(module):
    if module.logits_as_input:
        raise ValueError('此路径需要隐藏状态输入')
    return {'vocab': module.org_vocab_size, 'scale': module.scale, 'soft_cap': module.soft_cap,
            'head_dtype': str(module.head_dtype) if module.head_dtype is not None else None}


COMPOSITES = {MODEL + n for n in ('Qwen3Model', 'Qwen3DecoderLayer', 'Qwen3Attention', 'Qwen3ForCausalLM')}
COMPOSITES.add(BASE + 'models.qwen2.Qwen2MLP')
DESCRIBE = {**dict.fromkeys(LINEARS, projection), ATTENTION: attention, LOGITS: logits,
            ASCEND+'activation.AscendSiluAndMul': lambda module: {},
            ASCEND+'vocab_parallel_embedding.AscendVocabParallelEmbedding': vocabulary,
            ASCEND+'rotary_embedding.AscendRotaryEmbedding': rotary,
            ASCEND+'rotary_embedding.AscendApplyRotaryEmb': auxiliary, ASCEND+'layernorm.AscendRMSNorm': rms}


def descriptor(module, config):
    typ = type_name(module)
    if typ in COMPOSITES:
        attrs = {}
    elif typ in DESCRIBE:
        attrs = DESCRIBE[typ](module)
    else:
        return None
    return {'kind': 'qwen3.v1', 'config': config, **attrs}
