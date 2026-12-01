"""Bind msProbe's combined module-return callback to the real pre-forward inputs."""
from contextlib import ExitStack, contextmanager
from functools import wraps
import os
from threading import get_ident
from types import SimpleNamespace

from .gate import module_path, replace
from ..decode_cache.snapshots import observer_only


@contextmanager
def module_boundaries(collector, model, errors):
    processor = collector.module_processor
    combined = getattr(collector, 'forward_data_collect', None)
    if not callable(combined) or not isinstance(getattr(processor, 'module_stack', None), dict):
        yield
        return
    entered = {}
    on_input = collector.forward_input_data_collect
    on_output = collector.forward_output_data_collect

    def key(name, module, pid):
        return pid, get_ident(), id(module), name

    @wraps(on_input)
    def before(name, module, pid, module_input_output):
        if module_path(name) is not None:
            identity = key(name, module, pid)
            if identity in entered:
                return
            entered[identity] = module
        return on_input(name, module, pid, module_input_output)

    def pre_hook(path):
        def observe(module, args, kwargs):
            stack = processor.module_stack.get(get_ident(), [])
            if stack and module_path(stack[-1]) == path:
                try:
                    with observer_only():
                        before(stack[-1], module, os.getpid(), SimpleNamespace(args=args, kwargs=kwargs))
                except Exception as error:
                    errors.append({'module_path': path, 'reason': str(error)})
        return observe

    @wraps(on_output)
    def after(name, module, pid, module_input_output):
        if module_path(name) is not None and entered.pop(key(name, module, pid), None) is not module:
            errors.append({'native_name': name, 'reason': '模块返回没有同线程、同实例的前置输入'})
            return
        return on_output(name, module, pid, module_input_output)

    @wraps(combined)
    def returned(name, module, pid, module_input_output):
        if module_path(name) is not None:
            after(name, module, pid, module_input_output)
        return combined(name, module, pid, module_input_output)

    with ExitStack() as stack:
        replace(stack, collector, 'forward_input_data_collect', before)
        replace(stack, collector, 'forward_output_data_collect', after)
        replace(stack, collector, 'forward_data_collect', returned)
        for path, module in model.named_modules():
            if path:
                handle = module.register_forward_pre_hook(pre_hook(path), with_kwargs=True)
                stack.callback(handle.remove)
        yield
    if entered:
        errors.append({'reason': '模块前置输入缺少同一次调用的返回', 'native_names': [k[-1] for k in entered]})
