"""仅在已选 Eager 前向内冻结实际 Attention 和 GDN 后端调用。"""
from collections import Counter
from contextlib import ExitStack, contextmanager

from ..aclgraph.diagnostic import state
from ..aclgraph.diagnostic.export import export
from ..decode_cache.snapshots import observer_only


class StateWindow:
    eager = True

    def __init__(self, plan, folder, frame, architecture, model):
        self.plan, self.folder = plan, folder
        self.frame = {**frame, 'tensor_errors': [], 'tensors': []}
        self.rank = frame['rank']
        self.architecture, self.model = architecture, model
        self.modules, self.quantized, self.expected = {}, set(), set()
        self.static_gaps, self.events = [], []
        self.data = {'errors': []}
        self.bytes = 0

    def binding(self):
        return self.data

    def snapshot(self, value):
        import torch
        if torch.is_tensor(value):
            self.bytes += value.numel() * value.element_size()
            if self.bytes > 512 * 1024**2:
                raise ValueError('Eager 状态快照超出本前向字节预算')
            with observer_only():
                return value.detach().clone()
        if isinstance(value, tuple):
            return tuple(self.snapshot(v) for v in value)
        if isinstance(value, dict):
            return {k:self.snapshot(v) for k,v in value.items()}
        return value

    def event(self, binding, path, side, **values):
        try:
            event = {'path': path, 'side': side, **self.snapshot(values)}
            self.events.append(({'kind':'eager','forward_id':self.frame['forward_id']}, event))
        except (ValueError, TypeError, RuntimeError, OSError) as error:
            binding['errors'].append({'module_path':path,'reason':str(error)})

    @contextmanager
    def observe(self, rows, gaps, snapshots):
        with ExitStack() as self.scopes:
            state.install(self, dict(self.model.named_modules()), self.architecture)
            if self.plan['level'] == 'L1':
                self.plan = {**self.plan, 'targets':[r for r in self.plan['targets'] if r['module_path'] in self.expected]}
            yield
        with observer_only():
            export(self, snapshots, Counter())
        offset = max((r.get('last_ordinal', r['ordinal']) for r in rows), default=0) + 1
        for row in self.frame['tensors']:
            row['ordinal'] += offset
        rows.extend(self.frame['tensors'])
        gaps.extend(self.frame['tensor_errors'])
        gaps.extend(self.static_gaps)
        gaps.extend(self.data['errors'])
