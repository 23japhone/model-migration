"""在正式前端上下文中观察 engine_client.generate 的真实 ID 和最终输出。"""
from contextvars import ContextVar
from functools import wraps
import os
import inspect
import hashlib
import json
from time import monotonic

from . import state
from .batch import members
from .streaming import engine_event, traced_stream

CURRENT = ContextVar('verify_precision_request', default=None)


def wrap_client(client):
    if getattr(client, '_verify_precision_wrapped', False): return
    original = client.generate
    graph = 'VERIFY_EAGER_ROOT' in os.environ and (state.root() / 'graph.json').is_file()
    signature = inspect.signature(original)
    @wraps(original)
    async def generate(*args, **kwargs):
        target = CURRENT.get()
        from .aclgraph import trace_events
        graph_calls = trace_events.http_calls.get() if graph else None
        graph_tokens = []
        if graph_calls is not None:
            params = signature.bind(*args, **kwargs).arguments.get('sampling_params')
            graph_delta = getattr(getattr(params, 'output_kind', None), 'name', '') == 'DELTA'
        if target:
            folder, trace = target
            try:
                bound = signature.bind(*args, **kwargs)
                external = bound.arguments['request_id']
                target = members.publish_frontend(folder, trace, external)
                params = bound.arguments.get('sampling_params')
                delta = getattr(getattr(params, 'output_kind', None), 'name', '') == 'DELTA'
                tokens, prompt = [], []
            except Exception as error:
                state.fail(folder, error)
                target = None
        async for result in original(*args, **kwargs):
            if graph_calls is not None:
                try:
                    trace_events.engine_output(result, graph_calls, graph_tokens, graph_delta)
                except (ValueError, AttributeError, TypeError) as error:
                    graph_calls.append({'error':str(error)})
                    graph_calls = None
            if target:
                try:
                    engine_event(folder, result, external, tokens, delta, prompt)
                except Exception as error: state.fail(folder, error)
            yield result
    client.generate = generate
    client._verify_precision_wrapped = True


def install(cls, method):
    initialize, original = cls.__init__, getattr(cls, method)
    signature = inspect.signature(original)
    @wraps(initialize)
    def init(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        try:
            wrap_client(self.engine_client)
            state.ready('frontend', generation_contract=1, hooks=[method, 'engine_client.generate'])
        except Exception as error:
            state.write(state.root() / ('unavailable-' + method + '.json'), {'error': str(error)})
    @wraps(original)
    async def invoked(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        raw = bound.arguments.get('raw_request')
        trace = raw.headers.get('X-Precision-Trace') if raw is not None else None
        folder = members.frontend_folder(trace) if trace else None
        if not trace or not folder: return await original(self, *args, **kwargs)
        intent = state.read(folder/'intent.json')
        if not intent.get('session_mode') or trace != intent.get('trace_id'):
            state.fail(folder, '前端 trace 与采集租约不一致')
            return await original(self, *args, **kwargs)
        token = CURRENT.set((folder, trace))
        started = monotonic()
        streaming = False
        try:
            if hasattr(raw, 'json'):
                try:
                    payload = await raw.json()
                    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
                    state.write(folder/'frontend-payload-digest.json', {'sha256': hashlib.sha256(canonical).hexdigest(),
                                'http_sha256': hashlib.sha256(await raw.body()).hexdigest()})
                except Exception as error:
                    state.fail(folder, error)
            response = await original(self, *args, **kwargs)
            if hasattr(response, '__aiter__'):
                streaming = True
                return traced_stream(response, (folder, trace), CURRENT, started)
            if (folder/'frontend.json').exists():
                mapped = state.read(folder/'frontend.json')
                state.write(folder/'frontend.json', {**mapped, 'response_id': getattr(response, 'id', None)})
            return response
        except Exception as error:
            state.fail(folder, error)
            raise
        finally:
            if not streaming:
                state.write(folder/'frontend-end.json', {'trace_id': trace, 'request_wall_seconds': monotonic() - started})
            CURRENT.reset(token)
    cls.__init__ = init
    if 'VERIFY_EAGER_ROOT' in os.environ and (state.root() / 'graph.json').is_file():
        from .aclgraph.trace_events import frontend
        invoked = frontend(invoked)
    setattr(cls, method, invoked)
