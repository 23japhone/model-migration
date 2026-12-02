"""把模块实例、实参和动态父调用绑定在同一次目标前向内。"""
from contextlib import nullcontext
from functools import wraps
from threading import get_ident
from types import SimpleNamespace

from ..reference import type_name
from ...alignment.gate import replace
from . import descriptors, history


class Capture:
    def __init__(self, model, config, positions):
        self.model = model
        self.config = config
        self.positions = positions
        self.active = {}

    def enter(self, name, module, ordinal):
        stack = self.active.setdefault(get_ident(), [])
        relation = {}
        if stack:
            _, parent, parent_ordinal = stack[-1]
            role = edge(parent, module)
            relation = {'parent': parent_ordinal, 'role': role}
        stack.append((name, module, ordinal))
        return relation

    def leave(self, name):
        stack = self.active.get(get_ident(), [])
        if stack and stack[-1][0] == name:
            stack.pop()

    def inputs(self, module, args, kwargs):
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
                row['kv_prefix'] = history.collect(module, self.positions, lambda t: snap.tensor(t, True))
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


def edge(parent, child):
    for name, value in parent._modules.items():
        if value is child:
            return name
        if name == 'layers':
            for index, layer in enumerate(value):
                if layer is child:
                    return 'layers.' + str(index)
    return None
