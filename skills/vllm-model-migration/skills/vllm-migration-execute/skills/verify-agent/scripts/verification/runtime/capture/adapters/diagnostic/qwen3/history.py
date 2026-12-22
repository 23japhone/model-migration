"""在 Attention 入口读取单请求的分页历史，当前步 K/V 始终来自本次实参。"""
from ...decode_cache.plan import slot_ranges
from ...decode_cache.snapshots import fence


def active_slots(mapping, count):
    import torch
    if not isinstance(mapping, torch.Tensor) or mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError('KV 槽位映射需要整型张量')
    if mapping.ndim != 1 or len(mapping) < count:
        raise ValueError('KV 槽位映射缺少有效行')
    return mapping[:count].tolist()


def addresses(meta, positions, pages, page_size):
    length, = meta.seq_lens.tolist()
    start = length - meta.num_actual_tokens
    if start < 0 or not positions or positions != list(range(start, length)):
        raise ValueError('KV 有效长度与本次请求位置不符')
    table, = meta.block_tables.tolist()
    blocks = table[:(length + page_size - 1) // page_size]
    if len(blocks) * page_size < length or len(set(blocks)) != len(blocks):
        raise ValueError('有效前文的物理 KV 页缺失或重复')
    if any(b < 0 or b >= pages for b in blocks):
        raise ValueError('有效前文的物理 KV 页越界')
    slots = [blocks[i // page_size] * page_size + i % page_size for i in positions]
    if active_slots(getattr(meta, 'slot_mapping', None), len(positions)) != slots:
        raise ValueError('当前 KV 写槽与页表不符')
    return {'positions': positions, 'blocks': blocks, 'page_size': page_size, 'slots': slots}


def history_tensor(buffer, layout):
    import torch
    fence(buffer)
    length = layout['positions'][0]
    if not length:
        return buffer[0, :0]
    page = layout['page_size']
    blocks = layout['blocks'][:(length+page-1)//page]
    ranges = slot_ranges(blocks, page, length)
    return torch.cat([buffer[lo//page, :hi-lo] for lo, hi in ranges], dim=0)


def prefix_state(cache, meta, positions, save, *, heads_first=False):
    key, value = cache
    if key.ndim != 4 or key.shape != value.shape or key.dtype != value.dtype:
        raise ValueError('需要同形状的单卡分页 K/V')
    if str(key.dtype) != 'torch.bfloat16' or meta.causal is not True:
        raise ValueError('仅支持 BF16 因果注意力')
    if heads_first:
        key, value = key.transpose(1, 2), value.transpose(1, 2)
    result = addresses(meta, positions, key.shape[0], key.shape[1])
    for name, buf in (('key', key), ('value', value)):
        result[name] = save(history_tensor(buf, result))
    return result


def heads_first(module):
    key, value = module.kv_cache
    for name, buf in (('key_cache', key), ('value_cache', value)):
        live = getattr(module.impl, name, None)
        if live is not None and (live.data_ptr(), live.shape, live.stride()) != (buf.data_ptr(), buf.shape, buf.stride()):
            raise ValueError('注意力实际读取的缓存与本层分配不同')
    layout = getattr(module.impl, 'use_bnsd_kv_cache', None)
    if layout is None:
        axes = [axis for axis in (1, 2) if key.shape[axis] == module.num_kv_heads]
        if len(axes) != 1:
            raise ValueError('无法从本层头数确定 KV 页的布局')
        layout = axes[0] == 1
    if key.shape[1 if layout else 2] != module.num_kv_heads or key.shape[-1] != module.head_size:
        raise ValueError('KV 头数或头维度与当前注意力层不同')
    return layout


def collect(module, positions, save, *, batch=None):
    from vllm.forward_context import get_forward_context
    ctx = get_forward_context()
    name = module.layer_name
    if ctx.no_compile_layers[name] is not module:
        raise ValueError('注意力模块与当前前向上下文不同')
    meta = ctx.attn_metadata[name] if isinstance(ctx.attn_metadata, dict) else ctx.attn_metadata
    mappings = getattr(ctx, 'slot_mapping', None)
    if mappings is not None and not isinstance(mappings, dict):
        raise ValueError(f'{name} 的分层槽位映射格式无效')
    if mappings:
        count = meta.num_actual_tokens
        if name not in mappings:
            raise ValueError(f'{name} 在非空分层槽位映射中缺失')
        if active_slots(mappings[name], count) != active_slots(getattr(meta, 'slot_mapping', None), count):
            raise ValueError(f'{name} 的真实写槽与注意力元数据不同')
    if batch:
        from types import SimpleNamespace
        row = batch['batch_row']
        start, end = batch['token_range']
        if meta.query_start_loc[row:row+2].tolist() != [start, end]:
            raise ValueError('注意力实参的 Token 范围与目标成员不同')
        meta = SimpleNamespace(seq_lens=meta.seq_lens[row:row+1], block_tables=meta.block_tables[row:row+1],
                               slot_mapping=meta.slot_mapping[start:end], num_actual_tokens=end-start, causal=meta.causal)
    return prefix_state(module.kv_cache, meta, positions, save, heads_first=heads_first(module))
