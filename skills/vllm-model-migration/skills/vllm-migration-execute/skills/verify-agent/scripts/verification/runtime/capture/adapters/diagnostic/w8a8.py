"""Observe the effective Ascend W8A8 calls inside a single diagnostic forward."""
from contextlib import contextmanager, nullcontext
from . import w8a8_tp


FORMAT = 'w8a8-linear-call-v1'
KINDS = {'AscendW8A8LinearMethod':'static', 'AscendW8A8DynamicLinearMethod':'dynamic'}
OPS = {'vllm.quantize.default':'quantize', 'npu.npu_dynamic_quant.default':'quantize',
       'npu.npu_quant_matmul.default':'matmul'}
ERRORS = (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError, IndexError)


def check_runner(runner):
    from ..batch.workload import worker_policy
    if (runner.vllm_config.cache_config.enable_prefix_caching or (runner.use_async_scheduling and not worker_policy(runner))
            or not runner.model_config.enforce_eager):
        raise ValueError('W8A8 Dense 采集需要关闭前缀缓存，并核实 Eager worker 的实际调度模式')


def scheme_mode(module):
    method = getattr(module, 'quant_method', None)
    scheme = getattr(module, 'scheme', None) or getattr(method, 'quant_method', None)
    cls = type(scheme)
    name = cls.__name__
    if cls.__module__.startswith('vllm_ascend.quantization.methods.w8a8.') and callable(getattr(method, 'apply', None)):
        return KINDS.get(name)
    return None


def arguments(func, args, kwargs):
    fields = func._schema.arguments
    named = {field.name:value for field, value in zip(fields, args)}
    named.update(kwargs)
    return [named.get(field.name, field.default_value) for field in fields], named


def weight_layout(value):
    if value.device.type == 'cpu':  # CPU tensor fixtures use the same dispatcher evidence path.
        return 'ND'
    import torch_npu
    layout = torch_npu.get_npu_format(value)
    if layout == 2:
        return 'ND'
    if layout == 29:
        return 'FRACTAL_NZ'
    raise ValueError('W8A8 GEMM 权重布局未适配')


def logical_weight(value):
    layout = weight_layout(value)
    if layout == 'ND':
        return value, layout
    import torch_npu
    copy = torch_npu.npu_format_cast(value, 2)
    if (copy.shape, copy.dtype, weight_layout(copy)) == (value.shape, value.dtype, 'ND'):
        return copy, layout
    raise ValueError('W8A8 GEMM 权重缺少可核实的 FRACTAL_NZ 转换')


def snapshot_scope(tensor):
    if tensor.device.type == 'npu':
        from ..decode_cache.snapshots import observer_only
        return observer_only()
    return nullcontext()


class Calls:
    def __init__(self, mode, snap, positions, rank=0, size=1):
        self.mode = mode
        self.snap = snap
        self.rows = len(positions)
        self.rank, self.size = rank, size
        self.active = {}
        self.collective_issue = None

    @contextmanager
    def scope(self):
        if self.mode is None:
            yield
            return
        from torch.utils._python_dispatch import TorchDispatchMode
        collector = self

        class Observe(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return collector.call(func, args, kwargs or {})

        with w8a8_tp.observe(self) as issue, Observe():
            self.collective_issue = issue
            yield

    def begin(self, name, module):
        mode = scheme_mode(module) if self.mode is not None else None
        if mode is None:
            return False
        record = {'format':FORMAT, 'mode':mode}
        if self.mode != mode:
            record['issue'] = '实际 W8A8 Linear 配方与冻结诊断不符'
        if self.size > 1 and 'issue' not in record:
            try:
                record['tp'] = w8a8_tp.describe(module, self.rank, self.size, self.snap)
                if self.collective_issue and w8a8_tp.operation(record['tp']):
                    record['collective_issue'] = self.collective_issue
            except ERRORS as error:
                record['issue'] = str(error)
        self.active[name] = (module, record)
        return True

    def finish(self, name):
        if name not in self.active:
            return None
        _, record = self.active.pop(name)
        if not {'quantize','matmul'} <= record.keys():
            record.setdefault('issue', '本次 W8A8 模块缺少可关联的量化和 GEMM 调用')
        return record

    def communication(self, record, name, execute, value, dim, members):
        event = None
        try:
            if name != w8a8_tp.operation(record['tp']) or 'collective' in record:
                raise ValueError('W8A8 模块通信类型或次数与标准 TP 布局不符')
            if name == 'all_gather' and dim not in (-1, value.ndim-1):
                raise ValueError('W8A8 列并行需要沿最后一维收集')
            with snapshot_scope(value):
                event = {'operator':name,'members':members,'index':0,'input':self.snap.tree(value)}
        except ERRORS as error:
            record['collective_issue'] = str(error)
        result = execute()
        if event is not None:
            try:
                with snapshot_scope(result):
                    record['collective'] = {**event, 'output':self.snap.tree(result)}
            except ERRORS as error:
                record['collective_issue'] = str(error)
        return result

    def inputs(self, module, boundary, name, args, named):
        save = self.snap.tree
        if boundary == 'quantize':
            if self.rows and (args[0].ndim != 2 or args[0].size(0) != self.rows):
                raise ValueError('W8A8 激活行与实际目标前向的有效位置不同')
            features = {'input':save(args[0])}
            if name == 'vllm.quantize.default':
                features.update(zip(('input_scale','reciprocal','zero_point'), map(save,args[1:4]), strict=True))
            elif any(value is not None for key, value in named.items()
                     if key not in ('self','x','input','dst_type')):
                raise ValueError('W8A8 动态量化含未支持的平滑或分组实参')
            return features
        if any(value is not None for key, value in named.items()
               if key not in ('x1','x2','scale','pertoken_scale','bias','output_dtype')):
            raise ValueError('W8A8 GEMM 含未支持的额外实参')
        weight, layout = logical_weight(args[1])
        return {'input':save(args[0]), 'weight':self.snap.parameter(weight), 'weight_layout':layout,
                'weight_scale':self.snap.parameter(module.weight_scale), 'deq_scale':self.snap.parameter(args[2]),
                'token_scale':save(named.get('pertoken_scale')), 'bias':save(named.get('bias'))}

    def output(self, record, boundary, name, result, inputs):
        if boundary == 'quantize' and name == 'npu.npu_dynamic_quant.default':
            result, scale = result
            inputs['token_scale'] = self.snap.tree(scale)
        if boundary == 'matmul':
            inputs['output_dtype'] = str(result.dtype).removeprefix('torch.')
        record[boundary] = {'operator':name, **inputs, 'output':self.snap.tree(result)}

    def call(self, func, args, kwargs):
        name = str(func)
        boundary = OPS.get(name)
        if boundary is None or not self.active:
            return func(*args, **kwargs)
        module, record = self.active[next(reversed(self.active))]
        inputs = None
        if boundary in record:
            record['issue'] = '同一 W8A8 调用内的量化或 GEMM 边界重复'
        if 'issue' not in record:
            try:
                bound, named = arguments(func, args, kwargs)
                with snapshot_scope(bound[0]):
                    inputs = self.inputs(module, boundary, name, bound, named)
            except ERRORS as error:
                record['issue'] = str(error)
        result = func(*args, **kwargs)
        if inputs is not None:
            try:
                with snapshot_scope(bound[0]):
                    self.output(record, boundary, name, result, inputs)
            except ERRORS as error:
                record['issue'] = str(error)
        return result
