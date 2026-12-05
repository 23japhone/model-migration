"""只拦截真实 ATen/NPU 调用，已融合的内部操作不会产生虚构的 API 行。"""
from contextlib import contextmanager
from .markers import current
from .collectives import REDUCE

STANDARD = {'aten.mm.default', 'aten.bmm.default', 'aten.addmm.default', 'aten.linear.default',
            'aten.mul.Tensor', 'aten.add.Tensor', 'aten.rsqrt.default', 'aten.mean.dim',
            'aten.native_layer_norm.default'}
ASCEND = {REDUCE,'vllm.maybe_chunk_residual.default','vllm.unquantized_gemm.default','npu.npu_rms_norm.default', 'npu.npu_add_rms_norm.default','_C_ascend.npu_add_rms_norm_bias.default',
          '_C_ascend.npu_gemma_rms_norm.default'}


@contextmanager
def observe(owner):
    from torch.utils._python_dispatch import TorchDispatchMode
    if current.get() is owner:
        yield
        return

    class Dispatch(TorchDispatchMode):
        # HigherOrderOperator dispatch removes this mode before invoking __torch_dispatch__.
        supports_higher_order_operators = True

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            kwargs = kwargs or {}
            if name in STANDARD | ASCEND:
                return owner.operation(name, func, args, kwargs)
            if name != 'migration_diag.edge.default':
                binding = owner.binding()
                if binding and binding['stack']:
                    binding['events'].append({'path':binding['stack'][-1],'side':'opaque','operator':name})
            return func(*args, **kwargs)

    token = current.set(owner)
    try:
        with Dispatch():
            yield
    finally:
        current.reset(token)
