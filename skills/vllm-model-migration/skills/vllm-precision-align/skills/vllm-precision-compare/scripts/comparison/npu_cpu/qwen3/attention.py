"""按查询块计算因果 GQA，历史 K/V 不含任何本次前向的新行。"""
import math

from ..l0_data import load
from ..l0_modules import scalar


def causal_gqa(q, k, v, past_k, past_v, heads, kv_heads, dim, scale):
    import torch
    n = len(q)
    if any(type(v) is not int or v <= 0 for v in (heads, kv_heads, dim)) or heads % kv_heads:
        raise ValueError('Q/KV 头数或头维度无效')
    if q.shape != (n, heads*dim) or k.shape != (n, kv_heads*dim) or v.shape != k.shape:
        raise ValueError('当前 Q/K/V 形状不符')
    query = q.reshape(n, heads, dim)
    key, value = (a.reshape(n, kv_heads, dim) for a in (k, v))
    if past_k.shape != past_v.shape or past_k.shape[1:] != key.shape[1:]:
        raise ValueError('Q/KV 头映射或历史形状无效')
    key = torch.cat((past_k, key)).transpose(0, 1).float()
    value = torch.cat((past_v, value)).transpose(0, 1).float()
    group = heads // kv_heads
    indices = torch.arange(key.shape[1])
    output = torch.empty_like(query)
    for start in range(0, n, 32):
        stop = min(start + 32, n)
        mask = indices > torch.arange(start + len(past_k), stop + len(past_k))[:, None]
        for head in range(kv_heads):
            cols = slice(head * group, (head + 1) * group)
            qq = query[start:stop, cols].transpose(0, 1).float()
            scores = (qq @ key[head].T) * scale
            probs = scores.masked_fill(mask, -math.inf).softmax(-1)
            output[start:stop, cols] = (probs @ value[head]).transpose(0, 1)
    return output.reshape_as(q)


def from_capture(row, torch, end, query, key, value):
    history = row['kv_prefix']
    if 'unavailable' in history:
        raise ValueError('缺少当前层的 KV 历史：' + history['unavailable'])
    n = len(query)
    start = end - n
    if start < 0 or history['positions'] != list(range(start, end)):
        raise ValueError('缓存上下文与本次目标前文不符')
    page, blocks = history['page_size'], history['blocks']
    if page <= 0 or len(blocks) != (end+page-1)//page or len(set(blocks)) != len(blocks) or min(blocks) < 0:
        raise ValueError('缓存页表无效')
    if history['slots'] != [blocks[i//page]*page+i%page for i in range(start, end)]:
        raise ValueError('KV 缓存写入槽冲突')
    past = [load(history[k], torch).tensor for k in ('key', 'value')]
    if len(past[0]) != start or any(p.dtype != query.dtype for p in past):
        raise ValueError('历史 KV 长度或精度不符')
    hint = row['reference_hint']
    cfg = hint['config']
    return causal_gqa(query, key, value, *past, cfg['num_attention_heads'], cfg['num_key_value_heads'],
                      cfg['head_dim'], scalar(hint['scale']))
