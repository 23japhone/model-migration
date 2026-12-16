"""将实际 FIA/PA 调用或图参数更新的页表、长度和地址与导出的历史对齐。"""
from ..read_plan import install_reads
from .member import sequence_length


class Calls:
    def __init__(self,owner):
        self.owner = owner
        self.items = []

    def append(self,item):
        if self.owner.frame is not None:
            self.items.append(item)


class Source:
    def __init__(self,path,k,v):
        self.path = path
        self.addresses = (k.data_ptr(),v.data_ptr())

    def match(self,owner,length,count,scale,history):
        matches = []
        for path,kw in owner.read_calls.items:
            key = kw.get('key') if 'key' in kw else kw['key_cache']
            value = kw.get('value') if 'value' in kw else kw['value_cache']
            if path in (self.path,None) and (key.data_ptr(),value.data_ptr())==self.addresses:
                matches.append(kw)
        if len(matches)!=1:
            raise ValueError('本层缺少唯一的 FIA/PA 实际读取或图参数更新')
        kw, = matches
        index = (getattr(owner, 'frame', {}) or {}).get('batch_row', 0)
        return verify_read(kw, self.addresses, length, count, scale, history, index)


def verify_read(kw, addresses, length, count, scale, history, index):
    packed = kw.get('input_layout') == 'TND'
    real = sequence_length(kw, ('context_lens','actual_seq_lengths_kv','actual_seq_kvlen'), index, packed and history is None)
    q = sequence_length(kw, ('actual_seq_lengths','actual_seq_qlen'), index, packed, default=1)
    if (real,q)!=(length,count) or kw.get('scale',kw.get('scale_value')) != scale:
        raise ValueError('真实注意力读长、查询行或缩放与 CPU 参考不同')
    table = kw.get('block_table')
    result = {'backend':'PA' if 'context_lens' in kw else 'FIA','kv_length':real,'query_length':q,
              'addresses':list(addresses)}
    if history is None:
        if table is not None:
            raise ValueError('输入 K/V 与实际分页读取方式不同')
    else:
        width = history.cache.shape[1]
        pages = (length+width-1)//width
        if table is None or kw.get('block_size',width)!=width:
            raise ValueError('实际分页读取的页表或物理页宽不同')
        blocks = table[index,:pages].tolist()
        if blocks!=history.table[index,:pages].tolist():
            raise ValueError('FIA/PA 实际读取块与导出的历史 K/V 不符')
        result.update(blocks=blocks,block_size=width, batch_row=index)
    return result


def install(owner,impl,path):
    if not hasattr(owner,'read_calls'):
        owner.read_calls = Calls(owner)
        owner.updated_types = set()
    install_reads(impl,path,owner)
