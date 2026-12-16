"""单请求同步前向结束前，按实测页表导出本次注意力读取的有效 K/V。"""
from functools import wraps
from inspect import signature

from ...decode_cache.hooks import replace_method


class History:
    def __init__(self, owner, cache, metadata):
        self.cache = cache
        self.table = owner.snapshot(metadata.block_tables)

    def valid(self, expected, read):
        cache = self.cache
        if cache.ndim != 4 or read.get('kv_length') != expected or read.get('block_size')!=cache.shape[1]:
            raise ValueError('实际后端有效读长或 KV 物理布局与目标前文不同')
        width = cache.shape[1]
        pages = self.table[read.get('batch_row', 0), :(expected+width-1)//width].long()
        if pages.tolist()!=read.get('blocks') or pages.numel()*width < expected or int(pages.min())<0 or int(pages.max())>=cache.shape[0]:
            raise ValueError('有效 KV 页表不完整或越界')
        return cache.index_select(0,pages).flatten(0,1)[:expected]


def arguments(owner, impl, bound):
    meta = bound['attn_metadata']
    if (getattr(impl, 'sliding_window', None) not in (None, -1) or getattr(impl, 'sinks',None) is not None
            or getattr(impl,'alibi_slopes',None) is not None or getattr(impl,'enable_hamming_sparse',False)
            or getattr(impl,'logits_soft_cap',None) not in (None,0)
            or str(getattr(impl,'attn_type','')).split('.')[-1].lower() != 'decoder'):
        raise ValueError('该注意力需要额外的 CPU 掩码、量化或位置偏置语义')
    if meta.attn_state.name == 'PrefillNoCache':
        k,v = bound['key'],bound['value']
    else:
        k,v = (History(owner,cache,meta) for cache in (impl.key_cache,impl.value_cache))
    from .attention_read import Source
    key,value = (t.cache if isinstance(t,History) else t for t in (k,v))
    return bound['query'], k, v, impl.scale, Source(impl._diagnostic_path,key,value)


def install(owner, module, path):
    from .state import state_call
    impl = module.impl
    path += '.attention_output'
    owner.expected.add(path)
    if getattr(owner, 'eager', False):
        replace_method(owner.scopes, impl, '_diagnostic_path', path)
    else:
        impl._diagnostic_path = path
    from .attention_read import install as install_reads
    install_reads(owner,impl,path)

    def wrapper(original):
        params = signature(original)
        @wraps(original)
        def observed(*args, **kwargs):
            return state_call(owner,path,'ascend.attention_backend',
                              lambda:arguments(owner,impl,params.bind(*args,**kwargs).arguments),
                              lambda:original(*args,**kwargs), lambda out:out)
        return observed

    for name in ('forward_fused_infer_attention','forward_paged_attention'):
        replace_method(owner.scopes,impl,name,wrapper(getattr(impl,name)))
