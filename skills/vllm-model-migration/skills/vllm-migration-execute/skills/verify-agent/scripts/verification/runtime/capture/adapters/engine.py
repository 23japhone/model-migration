"""获知外部到内部请求 ID 映射，以及调度器处理停止条件后的输出。"""
from functools import wraps
import os
from inspect import getattr_static
from .bindings.arguments import request_after

from . import state
from .batch import single_dispatch
from .batch import members, scheduler as batch


def input_processor(cls):
    graph = 'VERIFY_EAGER_ROOT' in os.environ and (state.root() / 'graph.json').is_file()
    descriptor = getattr_static(cls, 'assign_request_id')
    original = descriptor.__func__ if isinstance(descriptor, (staticmethod, classmethod)) else descriptor
    request_of = request_after(original, 'request_id', 'external_req_id', 'prompt_token_ids')
    @wraps(original)
    def assign(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            request = request_of(*args, **kwargs)
            if graph:
                from .aclgraph.trace_events import map_request
                map_request(request)
            folder = members.engine_folder(request)
        except Exception as error:
            state.fail(state.root(), error)
            return result
        if folder:
            try:
                intent = state.read(folder / 'intent.json')
                expected = (state.read(folder / 'frontend.json')['external_id'] if intent.get('session_mode')
                            else 'cmpl-' + intent['request_id'] + '-0')
                if request.external_req_id == expected:
                    record = {'internal_id': request.request_id, 'external_id': request.external_req_id,
                              'prompt_ids': list(request.prompt_token_ids)}
                    features = getattr(request, 'mm_features', None)
                    if features:
                        from .image_capture import feature_info
                        record['mm_features'] = [feature_info(feature) for feature in features]
                    state.publish(folder / 'request.json', record)
            except Exception as error:
                state.fail(folder, error)
        return result
    cls.assign_request_id = type(descriptor)(assign) if isinstance(descriptor, (staticmethod, classmethod)) else assign


def scheduler(cls):
    from .decode_cache.plan import prepare_scheduler
    cache = prepare_scheduler(cls)
    batch.install(cls)
    init, update = cls.__init__, cls._update_request_with_output
    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs)
        state.ready('engine', **cache, hooks=['Scheduler._update_request_with_output'])
    request_of = request_after(update, 'request_id', 'num_output_tokens', 'get_finished_reason')
    @wraps(update)
    def accept(self, *args, **kwargs):
        result = update(self, *args, **kwargs)
        if not (batch.accepting.get() or state.active()):
            return result
        try:
            request = request_of(self, *args, **kwargs)
            plan = batch.accepting.get()
            if plan:
                batch.accepted(plan, request, result)
            else:
                single_dispatch.accepted(request, result)
        except Exception as error:
            state.fail(state.active() or state.root(), error)
        return result
    cls.__init__, cls._update_request_with_output = initialize, accept
