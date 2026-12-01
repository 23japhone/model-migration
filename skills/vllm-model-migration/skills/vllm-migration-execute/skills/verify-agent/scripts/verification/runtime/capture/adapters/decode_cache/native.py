"""观察当前执行上下文的原生算子调用，允许其他线程同时运行推理。"""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock

_lock = RLock()
_bindings = {}


class Binding:
    def __init__(self, original):
        self.original = original
        self.active = ContextVar('capture_native_observer', default=None)
        self.users = 0

    def __call__(self, *args, **kwargs):
        target = self.active.get() or self.original
        return target(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.original, name)


@contextmanager
def intercept(owner, name, decorate):
    key = (id(owner), name)
    with _lock:
        binding = _bindings.get(key)
        if binding is None:
            binding = Binding(getattr(owner, name))
            setattr(owner, name, binding)
            _bindings[key] = binding
        binding.users += 1
    try:
        token = binding.active.set(decorate(binding.original))
        try:
            yield
        finally:
            binding.active.reset(token)
    finally:
        with _lock:
            binding.users -= 1
            if binding.users == 0:
                if getattr(owner, name) is binding:
                    setattr(owner, name, binding.original)
                del _bindings[key]
