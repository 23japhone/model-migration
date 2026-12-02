"""在真实模块执行前复制原始输入，并生成可跨两次重放复核的内容摘要。"""
import hashlib
import json
import math
from tempfile import NamedTemporaryFile
import os


class Snapshots:
    def __init__(self, folder):
        self.folder = folder
        self.index = 0
        self.shared = {}

    def parameter(self, value):
        return self.tensor(value, True, shared=True)

    def tensor(self, value, persist, *, shared=False):
        import torch
        if value.layout != torch.strided or value.is_quantized or value.device.type == 'meta':
            raise ValueError('只支持可读取的稠密 Tensor')
        cpu = value.detach().resolve_conj().resolve_neg().to('cpu', copy=True, memory_format=torch.contiguous_format)
        octets = cpu.reshape(-1).view(torch.uint8).numpy()
        result = {'kind':'tensor', 'dtype':str(cpu.dtype).removeprefix('torch.'), 'shape':list(cpu.shape),
                  'value_sha256':hashlib.sha256(octets).hexdigest()}
        key = (result['value_sha256'], result['dtype'], tuple(result['shape']))
        if shared and key in self.shared:
            return self.shared[key]
        if persist:
            path = self.folder / f'module-tensor-{self.index}.pt'
            self.index += 1
            with NamedTemporaryFile(dir=self.folder, suffix='.part') as f:
                torch.save(cpu, f)
                f.flush()
                f.seek(0)
                from ..alignment.gate import stream_sha
                result.update(path=path.name, sha256=stream_sha(f))
                os.link(f.name, path)
        if shared:
            self.shared[key] = result
        return result

    def output(self, value):
        if type(value) in (tuple,list):
            return {'kind':type(value).__name__,'items':[self.output(v) for v in value]}
        if type(value) is dict and all(type(k) is str for k in value):
            return {'kind':'dict','items':{k:self.output(v) for k,v in value.items()}}
        try:
            return self.tree(value)
        except (ValueError, RuntimeError, TypeError, OSError) as error:
            return {'kind':'unavailable','reason':str(error)}

    def tree(self, value, persist=True):
        import torch
        if isinstance(value, torch.Tensor):
            return self.tensor(value, persist)
        if type(value) is float and not math.isfinite(value):
            raise ValueError('模块实参含不可保真编码的非有限 Python 浮点数')
        if value is None or type(value) in (str, int, bool, float):
            return value
        if type(value) in (list, tuple):
            return {'kind':type(value).__name__, 'items':[self.tree(v, persist) for v in value]}
        if type(value) is dict and all(type(k) is str for k in value):
            return {'kind':'dict', 'items':{k:self.tree(v, persist) for k,v in value.items()}}
        raise ValueError('不支持的模块实参或输出结构 ' + type(value).__qualname__)


def projection(node):
    if not isinstance(node, dict):
        return node
    kind = node['kind']
    if kind == 'tensor':
        return {key:node[key] for key in ('kind','dtype','shape','value_sha256')}
    items = node['items']
    if kind == 'dict':
        return {'kind':kind, 'items':{k:projection(v) for k,v in items.items()}}
    return {'kind':kind, 'items':[projection(v) for v in items]}


def input_digest(args, kwargs):
    content = {'args':projection(args), 'kwargs':projection(kwargs)}
    data = json.dumps(content, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()
