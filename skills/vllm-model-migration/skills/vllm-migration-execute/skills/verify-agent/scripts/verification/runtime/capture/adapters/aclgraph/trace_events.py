"""轻量记录前端请求、广播调度和实际执行的 rank，不导出设备张量。"""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from uuid import uuid4

from .. import state
from ..batch.single_dispatch import verify_suffix
from ..bindings.arguments import observe_arguments, request_after

http_calls = ContextVar('aclgraph_http_calls', default=None)
returned = ContextVar('aclgraph_schedule_returned', default=None)


def location(root, kind, identity):
    key = sha256(identity.encode()).hexdigest()
    return root / 'graph-traces' / kind / key


def publish_index(kind, key, record):
    path = location(state.root(), kind, key)
    path.parent.mkdir(exist_ok=True, parents=True)
    try:
        state.publish(path, record)
    except FileExistsError:
        state.write(path, {'error':'前端或引擎身份被重复使用'})


def frontend(method):
    @wraps(method)
    async def traced(*args, **kwargs):
        if not state.trace_active():
            return await method(*args, **kwargs)
        calls = []
        token = http_calls.set(calls)
        try:
            response = await method(*args, **kwargs)
            if hasattr(response, '__aiter__'):
                from .stream import traced as traced_stream
                return traced_stream(response, calls, http_calls, publish_http)
            response_id = getattr(response, 'id', None)
            if response_id:
                publish_http(response_id, calls, complete=True)
            return response
        finally:
            http_calls.reset(token)
    return traced


def publish_http(response_id, calls, *, complete):
    try:
        publish_index('responses', response_id, {'response_id':response_id, 'calls':calls, 'complete':complete})
    except OSError:
        pass  # 读取时由缺失的响应 ID 阻断该样本，不干扰正式 HTTP 输出。


def engine_output(result, calls, tokens, delta):
    from ..streaming import accumulate
    if len(result.outputs) != 1:
        return
    item, = result.outputs
    accumulate(tokens, item.token_ids, delta)
    if result.finished:
        calls.append({'external_id':result.request_id, 'finish_reason':str(item.finish_reason),
                      'stop_trigger':getattr(item, 'stop_reason', None), 'output_ids':list(tokens)})


def map_request(request):
    if not request.external_req_id or not state.trace_active():
        return
    folder = location(state.root(), 'requests', request.request_id)
    folder.mkdir(parents=True, exist_ok=True)
    mapping = {'internal_id':request.request_id, 'external_id':request.external_req_id,
               'prompt_length':len(request.prompt_token_ids or [])}
    if (state.root() / 'continuous-batch.json').is_file():
        mapping['prompt_ids'] = list(request.prompt_token_ids or [])
    try:
        state.publish(folder / 'identity.json', mapping)
        publish_index('externals', request.external_req_id, mapping)
    except OSError as error:
        state.fail(folder, error)


def bind(schedule, scheduler):
    if (state.root() / 'continuous-batch.json').exists():
        from ..batch.workload_trace import bind_steps
        return bind_steps(schedule, scheduler)
    if len(schedule.num_scheduled_tokens) != 1:
        return
    internal, = schedule.num_scheduled_tokens
    folder = location(state.root(), 'requests', internal)
    if not folder.exists():
        return
    fresh = [r for r in schedule.scheduled_new_reqs if r.req_id == internal]
    cached = schedule.scheduled_cached_reqs
    position = fresh[0].num_computed_tokens if fresh else cached.num_computed_tokens[cached.req_ids.index(internal)]
    request = scheduler.requests[internal]
    fid = getattr(schedule, '_verify_forward', {}).get('forward_id') or uuid4().hex
    step = {'internal_id':internal, 'forward_id':fid, 'position':position,
            'output_index':request.num_output_tokens, 'count':schedule.num_scheduled_tokens[internal],
            'phase':'prefill' if position < request.num_prompt_tokens else 'decode'}
    state.publish(folder / ('dispatch-'+fid+'.json'), step)
    schedule._verify_graph_step = step


def install_scheduler(cls):
    schedule, update, accept = cls.schedule, cls.update_from_output, cls._update_request_with_output
    schedule_of = observe_arguments(update, 'scheduler_output')
    request_of = request_after(accept, 'request_id', 'num_output_tokens', 'get_finished_reason')
    @wraps(schedule)
    def scheduled(self, *args, **kwargs):
        result = schedule(self, *args, **kwargs)
        try:
            bind(result, self)
        except Exception as error:
            for internal in result.num_scheduled_tokens:
                folder = location(state.root(), 'requests', internal)
                if folder.is_dir():
                    state.fail(folder, error)
        return result

    @wraps(update)
    def updated(self, *args, **kwargs):
        dispatched, = schedule_of(self, *args, **kwargs)
        step = getattr(dispatched, '_verify_graph_step', None)
        token = returned.set(getattr(dispatched, '_verify_workload_steps', {step['internal_id']: step} if step else {}))
        try:
            return update(self, *args, **kwargs)
        finally:
            returned.reset(token)

    @wraps(accept)
    def accepted(self, *args, **kwargs):
        result = accept(self, *args, **kwargs)
        steps = returned.get()
        if not steps or not result[0]:
            return result
        request = request_of(self, *args, **kwargs)
        step = steps.get(request.request_id)
        if step:
            folder = location(state.root(), 'requests', step['internal_id'])
            try:
                if request.request_id != step['internal_id'] or request.num_output_tokens != step['output_index'] + 1:
                    raise ValueError('接受事件与原始图请求调度位置不一致')
                token, = result[0]
                verify_suffix(request, [token])
                state.publish(folder / f"accepted-{step['output_index']}.json",
                              {'forward_id':step['forward_id'], 'token_id':token})
            except Exception as error:
                state.fail(folder, error)
        return result
    cls.schedule, cls.update_from_output, cls._update_request_with_output = scheduled, updated, accepted
