"""把模块实例、实参和动态父调用绑定在同一次目标前向内。"""
from contextlib import nullcontext
from functools import wraps
from types import SimpleNamespace

from ..reference import type_name
from ...alignment.gate import replace
from . import descriptors, history


class Capture:
    def __init__(self, model, config, positions, batch=None):
        self.model = model
        self.config = config
        self.positions = positions
        self.batch = batch

    def project(self, module, value):
        if not self.batch:
            return value
        cls = type_name(module)
        if cls not in descriptors.COMPOSITES and cls not in descriptors.DESCRIBE:
            return value
        if isinstance(value, (tuple, list)):
            return type(value)(self.project(module, item) for item in value)
        if isinstance(value, dict):
            return {k: self.project(module, v) for k, v in value.items()}
        if not getattr(value, 'ndim', 0):
            return value
        rows = self.batch['batch_layout']
        if cls == descriptors.LOGITS:
            if value.shape[0] != len(rows):
                raise ValueError('Qwen logits 模块输入输出未按实际采样行排列')
            index = self.batch['batch_row']
            return value[index:index + 1]
        if value.shape[0] != rows[-1]['token_range'][1]:
            raise ValueError('Qwen 模块的实参首轴无法绑定本次 packed Token')
        start, end = self.batch['token_range']
        return value[start:end]

    def inputs(self, module, args, kwargs):
        args, kwargs = self.project(module, args), self.project(module, kwargs)
        if type_name(module) != descriptors.LOGITS:
            return args, kwargs
        def head_ref(head):
            if head is not self.model.lm_head or type_name(head) != descriptors.HEAD:
                raise ValueError('logits 输入不是当前模型的输出头')
            descriptors.vocabulary(head)
            if head.weight.data_ptr() == self.model.model.embed_tokens.weight.data_ptr():
                raise ValueError('独立输出头与输入嵌入意外共享了权重')
            return {'module_type': descriptors.HEAD, 'weight': head.weight}
        if args:
            return (head_ref(args[0]), *args[1:]), kwargs
        return args, {**kwargs, 'lm_head': head_ref(kwargs['lm_head'])}

    def state(self, row, module, snap, errors):
        if type_name(module) == descriptors.ATTENTION:
            try:
                row['kv_prefix'] = history.collect(module, self.positions, lambda t: snap.tensor(t, True), batch=self.batch)
            except (AttributeError, ImportError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                row['kv_prefix'] = {'unavailable': str(error)}
                identity = {k: row[k] for k in ('module_path', 'occurrence', 'rank', 'ordinal')}
                errors.append({**identity, 'reason': '采集 KV 历史失败：' + str(error)})

    def missing_boundaries(self, rows):
        from collections import Counter
        complete = Counter(row['module_path'] for row in rows)
        return [path for path in ('@root', 'model', 'logits_processor') if complete[path] != 1]

    def wrap_root(self, stack, gate, observing=nullcontext):
        original = self.model.forward
        @wraps(original)
        def invoke(*args, **kwargs):
            with observing():
                gate.begin('@root', '@root', self.model, SimpleNamespace(args=args, kwargs=kwargs))
            result = original(*args, **kwargs)
            with observing():
                gate.end('@root', SimpleNamespace(output=result))
            return result
        replace(stack, self.model, 'forward', invoke)
