"""在指定前向按模块进入和返回采集，仅将失败调用内的 API 交给 msProbe 原生写盘。"""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from threading import get_ident
import os

from ..alignment.gate import module_path, replace
from .call_tree import Calls
from .gated_mlp import describe as describe_mlp
from .reference import hint, ordinary_forward, type_name
from .qwen3.capture import Capture
from .qwen3.descriptors import model_config, descriptor
from .snapshots import Snapshots, input_digest
from .w8a8 import Calls as W8A8Calls, scheme_mode


def autocast(torch):
    try:
        return any(torch.is_autocast_enabled(device) for device in ('cpu',torch._C._get_privateuse1_backend_name())
                   if device != 'privateuseone')
    except (AttributeError, TypeError, RuntimeError):
        return True


class ModuleGate:
    def __init__(self, plan, folder, rank, model, *, coverage=None, positions=(), batch=None, architecture=None):
        config = model_config(model, plan)
        self.batch = batch
        self.batch_states = None
        if batch and architecture:
            from .batch_states import StateWindow
            self.batch_states = StateWindow(plan, folder, batch, architecture, model)
        self.qwen = Capture(model, config, list(positions), batch) if config else None
        from .qwen3.descriptors import COMPOSITES, DESCRIBE
        self.qwen_types = COMPOSITES | DESCRIBE.keys()
        self.rank = rank
        self.level = plan['level']
        self.calls = Calls()
        self.model = model
        self.tp_size = plan.get('topology', {}).get('npu', {}).get('tp_size', 1)
        self.targets = {(t['module_path'],t['occurrence']):t for t in plan['targets'] if t['rank'] == rank}
        self.w8a8_peers = {(t['module_path'],t['occurrence']):t for t in plan.get('w8a8_peers',[]) if t['rank'] == rank}
        self.names = {id(module):name for name,module in model.named_modules() if name}
        self.coverage = coverage
        self.eligible = (coverage.original_forward if coverage else
                         {id(m) for m in model.modules() if ordinary_forward(m)})
        self.counts = Counter()
        self.pending = {}
        self.api = {}
        self.ordinal = 0
        self.rows = []
        self.errors = []
        self.snap = Snapshots(folder)
        count = batch['batch_layout'][-1]['token_range'][1] if batch else len(positions)
        self.w8a8 = W8A8Calls(plan.get('w8a8_mode'), self.snap, range(count), rank, self.tp_size)

    @contextmanager
    def intercept(self, collector):
        with ExitStack() as stack:
            stack.enter_context(self.w8a8.scope())
            if self.batch_states:
                stack.enter_context(self.batch_states.observe(self.rows, self.errors, self.snap))
            if self.coverage:
                self.coverage.start()
                stack.callback(self.check_coverage)
            replace(stack, collector, 'should_collect', lambda name,pid: pid == os.getpid() and name in self.api)
            for side in ('input','output'):
                method = f'forward_{side}_data_collect'
                native = getattr(collector, method)
                replace(stack, collector, method, partial(self.observe, side, native, collector.module_processor))
            yield
        if self.api:
            self.errors.append({'rank':self.rank,'reason':'API 缺少对应的返回回调','apis':sorted(self.api)})
        self.check_w8a8_coverage()
        for row in self.pending.values():
            self.errors.append({**self.identity(row), 'reason':'模块回调未返回'})
        if self.qwen and self.level == 'L0':
            for path in self.qwen.missing_boundaries(self.rows):
                self.errors.append({'rank': self.rank, 'module_path': path, 'reason': '目标前向缺少唯一完整的 Qwen3 调用'})
        observed = {(r['module_path'],r['occurrence']) for r in self.rows}
        for key, target in self.targets.items():
            if key not in observed:
                self.errors.append({**target, 'reason':'目标模块调用未取得完整、输入相同的进出回调'})

    def check_w8a8_coverage(self):
        if self.w8a8.mode and self.level == 'L0' and not any('w8a8' in row for row in self.rows):
            self.errors.append({'rank':self.rank,'reason':'目标前向未观察到声明的 W8A8 Dense 调用'})

    def check_coverage(self):
        actual = self.coverage.finish()['modules']
        seen = Counter(actual['begin'])
        completed = Counter(actual['end'])
        names = seen.keys() | self.counts.keys()
        if self.qwen:
            names.discard('@root')  # 根调用由独立的 forward 包装记录。
        for name in sorted(names):
            if self.counts[name] != seen[name] or completed[name] != seen[name]:
                self.errors.append({'rank':self.rank,'module_path':name,'reason':'实际 forward 与 msProbe 回调数量不同'})

    @staticmethod
    def identity(row):
        return {k:row[k] for k in ('module_path','rank','occurrence','ordinal')}

    def observe(self, side, native, processor, name, module, pid, module_input_output):
        if pid != os.getpid():
            return
        path = module_path(name)
        if path is None:
            return self.observe_api(side, native, processor, name, module, pid, module_input_output)
        if self.names.get(id(module)) != path:
            self.errors.append({'rank':self.rank,'module_path':path,'reason':'msProbe 模块路径与执行的模型对象不符'})
            return
        if side == 'input':
            if path == 'model' and '@root' in self.pending and self.level == 'L1':
                self.pending['@root']['native_name'] = name  # 根 forward 直接委托给这个已观察到的 model 调用。
            self.begin(name, path, module, module_input_output)
        else:
            self.end(name, module_input_output)
            if self.level == 'L1':
                try:
                    native(name, module, pid, module_input_output)
                except (AttributeError, OSError, ValueError, RuntimeError, TypeError) as error:
                    self.errors.append({'rank':self.rank,'module_path':path,'reason':str(error)})

    def begin(self, name, path, module, io):
        index = self.counts[path]
        self.counts[path] += 1
        self.ordinal += 1
        key = (path,index)
        persist = self.level == 'L0'
        if not persist and key not in self.targets and key not in self.w8a8_peers:
            return
        row = {'module_path':path,'occurrence':index,'rank':self.rank,'ordinal':self.ordinal,
               'native_name':name,'module_type':type_name(module)}
        if self.batch:
            row.update(batch_scope='physical_forward', token_range=self.batch['token_range'], batch_row=self.batch['batch_row'])
        try:
            args, kwargs = io.args, io.kwargs or {}
            if persist:
                row['parent_call'] = self.calls.enter(name, module, self.ordinal)
            if self.qwen:
                if persist:
                    row['qwen3_call'] = row['parent_call']
                args, kwargs = self.qwen.inputs(module, args, kwargs)
                if self.batch and type_name(module) in self.qwen_types:
                    row['batch_scope'] = 'member'
            save_inputs = persist or self.w8a8.mode is not None and scheme_mode(module) is not None
            args = self.snap.tree(args, save_inputs)
            kwargs = self.snap.tree(kwargs, save_inputs)
            row['input_sha256'] = input_digest(args, kwargs)
            if not persist:
                self.bind_l1_input(row, key)
            self.record_state(name, row, module, args, kwargs)
            self.pending[name] = row
        except (AttributeError, ValueError, RuntimeError, TypeError, OSError, KeyError, ImportError, IndexError) as error:
            self.errors.append({**self.identity(row), 'reason':str(error)})

    def bind_l1_input(self, row, key):
        target = self.targets.get(key)
        authorized = target if target is not None else self.w8a8_peers[key]
        if row['input_sha256'] != authorized['input_sha256']:
            raise ValueError('L1 模块实际输入未复现 L0 同一 rank 调用')
        if target is None:
            row['w8a8_peer'] = True

    def record_state(self, name, row, module, args, kwargs):
        if self.w8a8.begin(name, module):
            row.update(args=args, kwargs=kwargs, reference_hint={'kind':'w8a8.linear'})
        elif self.level == 'L0':
            row.update(args=args, kwargs=kwargs, **self.module_state(module))
            if self.qwen and row['reference_hint']['kind'] == 'qwen3.v1':
                self.qwen.state(row, module, self.snap, self.errors)
        if self.level == 'L1':
            row['api_names'] = []

    def module_state(self, module):
        import torch
        def values(named):
            recursive = reference['kind'] == 'torch.nn.Sequential'
            return {key:self.snap.parameter(val) for key,val in named(recurse=recursive, remove_duplicate=False)}
        try:
            extras = {}
            reference = {'kind':'unresolved'}
            if not autocast(torch) and id(module) in self.eligible:
                mlp = describe_mlp(module, self.model, self.eligible, self.tp_size)
                if mlp is not None:
                    extras['upstream_mlp'] = mlp
                reference = (descriptor(module, self.qwen.config) if self.qwen else None) or hint(module, self.eligible)
        except (AttributeError, TypeError, ValueError) as error:
            reference = {'kind':'unresolved', 'reason': str(error)}
        return {'parameters':values(module.named_parameters), 'buffers':values(module.named_buffers),
                'training':module.training,'reference_hint':reference, **extras}

    def end(self, name, io):
        quantized = self.w8a8.finish(name)
        if self.level == 'L0':
            self.calls.leave(name)
        row = self.pending.pop(name, None)
        if row is None:
            return
        try:
            if quantized is not None:
                row['w8a8'] = quantized
                if self.level == 'L1':
                    row['output'] = self.snap.output(io.output)
            if self.level == 'L0':
                row['last_ordinal'] = self.ordinal
                value = self.qwen.project(module=self.model.get_submodule(row['module_path']) if row['module_path'] != '@root' else self.model,
                                          value=io.output) if row.get('batch_scope') == 'member' else io.output
                row['output'] = self.snap.output(value)
            self.rows.append(row)
        except (ValueError, RuntimeError, TypeError, OSError) as error:
            self.errors.append({**self.identity(row),'reason':str(error)})

    def selected_ancestors(self, processor):
        node = processor.api_parent_node.get(get_ident())
        seen, selected = set(), []
        while node and node not in seen:
            if node in self.pending and not self.pending[node].get('w8a8_peer'):
                selected.append(self.pending[node])
            seen.add(node)
            node = getattr(processor,'module_node',{}).get(node)
        root = self.pending.get('@root')
        if root and root['native_name'] in seen:
            selected.append(root)
        return selected

    def observe_api(self, side, native, processor, name, module, pid, io):
        if self.level != 'L1':
            return
        if side == 'input':
            if not self.pending:
                return
            owners = self.selected_ancestors(processor)
            if not owners:
                return
            self.api[name] = True
            for row in owners:
                row['api_names'].append(name)
        if name in self.api:
            try:
                native(name, module, pid, io)
            except (AttributeError, OSError, ValueError, RuntimeError, TypeError) as error:
                self.errors.append({'rank':self.rank,'api':name,'reason':str(error)})
            finally:
                if side == 'output':
                    self.api.pop(name, None)
