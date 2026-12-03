"""从当前解释器选择已安装的上游父前向，数值比较不参与候选选择。"""
from contextlib import redirect_stdout
from importlib import import_module, metadata
from types import SimpleNamespace
import sys

from .torch_layer import source_digest


def provenance(package, cls):
    fn = cls.forward
    return {'package': package, 'version': metadata.version(package),
            'implementation': fn.__module__ + '.' + fn.__qualname__, 'sha256': source_digest(fn)}


def vllm_parent(typ, hint):
    module, _, name = typ.rpartition('.')
    if not module.startswith('vllm.model_executor.models.') or not name.isidentifier():
        return None
    try:
        with redirect_stdout(sys.stderr):
            cls = getattr(import_module(module), name, None)
        if not isinstance(cls, type) or cls.__module__ != module:
            return None
        info = provenance('vllm', cls)
        if info['sha256'] != hint['forward_sha256']:
            return None
        return cls.forward, info
    except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError, metadata.PackageNotFoundError):
        return None


def vllm_forward(parent, torch, weights, x):
    from .swiglu import gated

    def projection(weight):
        def apply(value):
            return torch.nn.functional.linear(value, weight), None
        return apply

    children = SimpleNamespace(gate_up_proj=projection(weights[0]), act_fn=gated, down_proj=projection(weights[1]))
    return parent(children, x)
