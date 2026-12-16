"""将单请求的接受事件绑定到 update_from_output 正在消费的调度结果。"""
from contextvars import ContextVar
from uuid import uuid4

from .. import state

current = ContextVar('capture_returned_dispatch', default=None)


def bind(schedule, scheduler):
    folder, internal = state.mapped()
    if folder is None or internal not in schedule.num_scheduled_tokens:
        return
    if getattr(schedule, '_verify_forward', None) is not None:
        return
    request = scheduler.requests[internal]
    steps = getattr(schedule, '_verify_workload_steps', {})
    if internal in steps:
        schedule._verify_forward = {k: steps[internal][k] for k in ('internal_id', 'forward_id', 'output_index', 'count')}
        schedule._verify_graph_step = steps[internal]
        return
    identity = {'internal_id': internal, 'forward_id': getattr(schedule, '_verify_prefix_forward_id', None) or uuid4().hex,
                'output_index': request.num_output_tokens, 'count': schedule.num_scheduled_tokens[internal]}
    schedule._verify_forward = identity


def accepted(request, result):
    folder, internal = state.mapped()
    if folder is None or request.request_id != internal or not result[0]:
        return
    verify_suffix(request, result[0])
    pred = current.get()
    index = request.num_output_tokens - 1
    if (pred is None or pred['internal_id'] != internal or pred['output_index'] != index
            or len(result[0]) != 1):
        raise ValueError('调度器实际返回的前向与请求或输出位置不一致')
    state.publish(folder / f'accepted-{index}.json', {'internal_id': internal, 'output_index': index,
                  'forward_id': pred['forward_id'], 'token_id': result[0][0],
                  'finish_reason': str(request.get_finished_reason()) if result[1] else None})


def verify_suffix(request, accepted_ids):
    tokens = getattr(request, 'output_token_ids', None)
    if tokens is None or len(tokens) != request.num_output_tokens:
        raise ValueError('请求的实际输出 Token 历史缺失或长度不一致')
    if list(tokens[-len(accepted_ids):]) != list(accepted_ids):
        raise ValueError('接受回调输出与请求实际追加的 Token 不同')
