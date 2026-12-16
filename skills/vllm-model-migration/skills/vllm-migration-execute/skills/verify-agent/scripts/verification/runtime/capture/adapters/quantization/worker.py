"""只记录本次验收请求中成功返回的量化调用及捕获它的图。"""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import json
import os

from .. import parallel, state
from ..aclgraph.replay import capturing
from ..aclgraph.trace_events import location
from ..bindings.arguments import observe_arguments
from .inventory import inspect
from .resolver import selections

calls = ContextVar('quantized_forward_calls', default=None)


def observe_method(method, owners):
    original = method.apply

    @wraps(original)
    def applied(*args, **kwargs):
        import torch
        compiling = getattr(getattr(torch, 'compiler', None), 'is_compiling', None)
        if compiling and compiling():
            return original(*args, **kwargs)
        result = original(*args, **kwargs)
        layer = args[0] if args else kwargs.get('layer')
        path = owners.get(id(layer))
        if path is None:
            return result
        binding = capturing.get()
        if binding is not None:
            graph = binding.get('active_quant_graph')
            if graph is not None:
                binding.setdefault('quant_graph_calls', {}).setdefault(graph, set()).add(path)
        elif calls.get() is not None:
            calls.get().add(path)
        return result

    method.apply = applied


def bind(runner, selected):
    declaration = (state.root() / 'quantization.json').read_bytes()
    inventory, methods = inspect(runner, json.loads(declaration), selected)
    runner._quant_paths = set(methods)
    group = parallel.worker_group(runner)
    if getattr(runner, 'speculative_config', None):
        raise ValueError('量化验收需要普通生成前向')
    from ..batch.workload import worker_policy
    if not worker_policy(runner) and getattr(runner, 'use_async_scheduling', None) is not False:
        raise ValueError('量化验收缺少实际同步 runner')
    if not (state.root() / 'graph.json').exists() and getattr(runner.model_config, 'enforce_eager', None) is not True:
        raise ValueError('量化 Eager 验收缺少实际 Eager runner')
    layers = dict(runner.get_model().named_modules())
    owners = {id(layers[path]):path for path in methods}
    for method in {id(m):m for m in methods.values()}.values():
        observe_method(method, owners)
    rank = group['rank']
    state.ready(f'quant-rank{rank}', **group, inventory=inventory, declaration_sha256=sha256(declaration).hexdigest())
    return rank


def install(cls):
    load, execute = cls.load_model, cls.execute_model
    schedule_of = observe_arguments(execute, 'scheduler_output')

    @wraps(load)
    def loaded(self, *args, **kwargs):
        with selections(self) as selected:
            result = load(self, *args, **kwargs)
        try:
            self._quant_rank = bind(self, selected)
        except Exception as error:
            state.fail(state.root(), error)
        return result

    @wraps(execute)
    def scheduled(self, *args, **kwargs):
        schedule, = schedule_of(self, *args, **kwargs)
        step = getattr(schedule, '_verify_graph_step', None)
        steps = getattr(schedule, '_verify_workload_steps', None)
        if step is None or not hasattr(self, '_quant_rank'):
            return execute(self, *args, **kwargs)
        if not steps and (not (state.root() / 'quantization-active').exists() or
                          dict(schedule.num_scheduled_tokens) != {step['internal_id']:step['count']}):
            return execute(self, *args, **kwargs)
        seen = set()
        token = calls.set(None)
        self._quant_window = (set(steps or [step['internal_id']]), seen)
        try:
            result = execute(self, *args, **kwargs)
        finally:
            calls.reset(token)
            self._quant_window = None
        for member in (steps or {step['internal_id']: step}).values():
            folder = location(state.root(), 'requests', member['internal_id'])
            try:
                state.publish(folder / f"quant-{self._quant_rank}-{member['forward_id']}.json",
                              {'rank':self._quant_rank, 'pid':os.getpid(), 'step':member, 'calls':sorted(seen)})
            except OSError as error:
                state.fail(folder, error)
        return result

    cls.load_model, cls.execute_model = loaded, scheduled
    observe_forward(cls)


def observe_forward(cls):
    forward = cls._model_forward

    @wraps(forward)
    def invoked(self, *args, **kwargs):
        window = getattr(self, '_quant_window', None)
        if not window or set(self.input_batch.req_ids) != window[0]:
            return forward(self, *args, **kwargs)
        token = calls.set(window[1])
        try:
            return forward(self, *args, **kwargs)
        finally:
            calls.reset(token)
    cls._model_forward = invoked
