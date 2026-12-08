"""在捕图阶段插入设备复制，目标 replay 后按真实调用及图外执行顺序封存。"""
from collections import Counter
from contextlib import ExitStack

from ...diagnostic.reference import type_name
from ...diagnostic.snapshots import Snapshots
from ..replay import capturing, active
from . import markers, modules, operations
from .quantization.capture import storage


class GraphDiagnostic:
    def __init__(self, model, architecture, rank, max_bytes=512 * 1024**2, capture_sizes=(), *, capture_w8a8=True,
                 tp_size=1):
        self.rank, self.max_bytes = rank, max_bytes
        self.tp_size = tp_size
        self.bytes = 0
        self.bucket_bytes = Counter()
        self.bucket_limit = max_bytes // (len(set(capture_sizes or ())) + 1)
        self.modules = {}
        self.expected = set()
        self.static_gaps = []
        self.frame = None
        self.scopes = ExitStack()
        self.immutable = {p.untyped_storage().data_ptr() for p in model.parameters() if p.numel()}
        markers.register()
        self.install_modules(model, capture_w8a8)
        self.quantized = {path for path,(_,desc) in self.modules.items() if desc['kind']=='w8a8.linear'}
        if architecture['layers']:
            from .state import install
            install(self, dict(model.named_modules()), architecture)

    def install_modules(self,model,capture_w8a8):
        for path,module in model.named_modules():
            if not path:
                continue
            try:
                desc = modules.describe(module,capture_w8a8=capture_w8a8)
                if desc is None:
                    if not any(module.children()):
                        self.static_gaps.append({'rank':self.rank,'module_path':path,
                            'module_type':type_name(module),'reason':'该叶子模块没有已核实的图 CPU 参考'})
                    continue
                self.modules[path] = (module,desc)
                self.expected.add(path)
                markers.install(path,module)
            except (TypeError,ValueError,AttributeError,RuntimeError) as error:
                self.static_gaps.append({'module_path':path,'rank':self.rank,'reason':str(error)})

    def dispatch(self):
        return operations.observe(self)

    def binding(self):
        binding = capturing.get()
        if binding is None:
            if self.frame is None or active.get() is None:
                return None
            binding = self.direct
        return binding.setdefault('diagnostic', {'events': [], 'stack': [], 'errors': [], 'bytes':0})

    def snapshot(self, value):
        import torch
        if torch.is_tensor(value):
            if value.untyped_storage().data_ptr() in self.immutable:
                return value.detach()
            size = value.numel() * value.element_size()
            static = capturing.get()
            bucket = None if static is None else static.get('diagnostic_bucket')
            occupied = self.bucket_bytes[bucket]
            if size > min(self.max_bytes-self.bytes, self.bucket_limit-occupied):
                raise ValueError(f'图诊断快照字节预算不足 bucket={bucket}, used={occupied}, requested={size}, limit={self.bucket_limit}')
            result = value.detach().clone()
            self.bytes += size
            self.bucket_bytes[bucket] += size
            self.binding()['bytes'] += size
            return result
        if isinstance(value, (tuple,list)):
            return type(value)(self.snapshot(v) for v in value)
        if isinstance(value, dict):
            return {k:self.snapshot(v) for k,v in value.items()}
        return value

    def event(self, binding, path, side, **values):
        try:
            saved = self.snapshot(values)
            binding['events'].append({'path':path,'side':side,**saved})
        except (RuntimeError, ValueError, TypeError) as error:
            binding['errors'].append({'module_path':path,'reason':str(error)})

    def marker(self, values, path, side, layout):
        binding = self.binding()
        if binding is None:
            return
        if side == 'input':
            binding['stack'].append(path)
            keys = layout.split(',') if layout else []
            count = len(values) - len(keys)
            self.event(binding, path, side, args=tuple(values[:count]), kwargs=dict(zip(keys, values[count:])))
        else:
            if binding['stack'] and binding['stack'][-1] == path:
                binding['stack'].pop()
            links = {'w8a8_output':storage(values[0])} if path in self.quantized else {}
            self.event(binding, path, side, output=tuple(values) if layout == 'tuple' else values[0], **links)

    def operation(self, name, func, args, kwargs):
        binding = self.binding()
        if binding is None or not binding['stack']:
            return func(*args, **kwargs)
        path = binding['stack'][-1]
        from .collectives import REDUCE, group
        extra = {'group':group(args,kwargs)} if name == REDUCE else {}
        self.event(binding, path, 'api_input', operator=name, args=args, kwargs=kwargs, **extra)
        value = func(*args, **kwargs)
        self.event(binding, path, 'api_output', operator=name, output=value)
        return value

    def start(self, folder, frame, plan):
        self.frame, self.folder, self.plan = frame, folder, plan
        self.direct = {}
        self.conv_updates = {}
        if hasattr(self,'read_calls'):
            self.read_calls.items.clear()
        self.events = []
        self.used = set()
        frame.update(tensors=[], tensor_errors=list(self.static_gaps) if plan['level']=='L0' else [])
        if plan.get('w8a8_mode') and not self.quantized:
            frame['tensor_errors'].append({'rank':self.rank,'reason':'未发现可观察的 W8A8 Dense 图模块'})

    def flush_direct(self):
        data = self.direct.get('diagnostic', {})
        self.events.extend(({'kind':'outside_graph','forward_id':self.frame['forward_id']}, e)
                           for e in data.get('events', []))
        data.get('events', []).clear()
        self.frame['tensor_errors'].extend(data.get('errors', []))
        data.get('errors', []).clear()

    def replayed(self, item):
        self.flush_direct()
        source = {k:item[k] for k in ('graph_id','ordinal')}
        data = item['binding'].get('diagnostic', {})
        if item['graph_id'] in self.used:
            self.frame['tensor_errors'].append({'reason':'同一静态图缓冲区在导出前已被覆盖'})
            self.events = [(s,e) for s,e in self.events if s.get('graph_id') != item['graph_id']]
            return
        self.used.add(item['graph_id'])
        self.events.extend(({'kind':'graph',**source}, e) for e in data.get('events', []))
        self.frame['tensor_errors'].extend(data.get('errors', []))

    def finish(self):
        from .export import export
        self.flush_direct()
        try:
            export(self, Snapshots(self.folder), Counter())
        finally:
            released = self.direct.get('diagnostic', {}).get('bytes',0)
            self.bytes -= released
            self.bucket_bytes[None] -= released
            self.quantized_calls = None
            self.frame = self.direct = self.events = None
