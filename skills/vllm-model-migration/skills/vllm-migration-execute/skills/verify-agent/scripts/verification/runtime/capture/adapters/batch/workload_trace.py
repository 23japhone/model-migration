"""同一物理前向广播一个 ID，按 runner 实收行保存每个正式响应的归属。"""
import os
from uuid import uuid4

from .. import state
from ..aclgraph.trace_events import location
from .worker import input_rows


def bind_steps(output, scheduler):
    counts = output.num_scheduled_tokens
    if not counts:
        return
    fid = getattr(output, '_verify_forward', {}).get('forward_id') or uuid4().hex
    cached = output.scheduled_cached_reqs
    positions = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    positions.update((r.req_id, r.num_computed_tokens) for r in output.scheduled_new_reqs)
    steps = {}
    for internal, count in counts.items():
        folder = location(state.root(), 'requests', internal)
        if not (folder / 'identity.json').is_file():
            return  # 无法归属的同批成员使整次布局不可核实。
        req = scheduler.requests[internal]
        pos = positions[internal]
        steps[internal] = dict(internal_id=internal, forward_id=fid, position=pos, count=count,
                               phase='prefill' if pos < req.num_prompt_tokens else 'decode',
                               output_index=max(0, pos + count - req.num_prompt_tokens),
                               members=list(counts))
    for internal, step in steps.items():
        state.publish(location(state.root(), 'requests', internal) / ('dispatch-' + fid + '.json'), step)
    output._verify_workload_steps = steps
    target = getattr(output, '_verify_forward', {})
    if target:
        target.update(forward_id=fid, output_index=steps[target['internal_id']]['output_index'])
    output._verify_graph_step = steps.get(target.get('internal_id')) or next(iter(steps.values()))


def capture_rows(rec, steps, ids, positions):
    planned = {key: {**step, 'trace_id': key} for key, step in steps.items()}
    rows = input_rows(planned, rec.runner, ids, positions)
    if rec.frame is not None:
        rec.frame['batch_layout'] = rows
    for row in rows:
        step = steps[row['internal_id']]
        folder = location(state.root(), 'requests', row['internal_id'])
        path = folder / f"layout-{rec.rank}-{step['forward_id']}.json"
        state.publish(path, {'step': step, 'rank': rec.rank, 'pid': os.getpid(), 'rows': rows})


def member_metadata(frame):
    rows = frame['batch_layout']
    row, = [item for item in rows if item['internal_id'] == frame['internal_id']]
    start, end = row['token_range']
    if len(row['input_ids']) != frame['count'] or not start <= row['logits_index'] < end:
        raise ValueError('采样行不属于目标成员的有效区间')
    return dict(input_ids=row['input_ids'], positions=row['positions'], position_axes=[row['positions']],
                token_range=[start, end], batch_row=row['batch_row'], packed_logits_index=row['logits_index'],
                logits_indices=[row['logits_index'] - start])


def observed_prefix(frame, prompt):
    internal = frame['internal_id']
    folder = location(state.root(), 'requests', internal)
    tokens = dict(enumerate(prompt))
    for path in folder.glob(f"layout-{frame['rank']}-*.json"):
        row, = (r for r in state.read(path)['rows'] if r['internal_id'] == internal)
        for pos, token in zip(row['positions'], row['input_ids'], strict=True):
            if tokens.setdefault(pos, token) != token:
                raise ValueError('同一请求位置出现不同的实收 Token')
    end = frame['positions'][-1] + 1
    return [tokens[i] for i in range(len(prompt), end)]


def sampled_tokens(frame, result):
    rows = frame.get('batch_layout', [{'internal_id': frame['internal_id']}])
    if result.req_id_to_index != {r['internal_id']: i for i, r in enumerate(rows)} or len(result.sampled_token_ids) != len(rows):
        raise ValueError('输出的采样行与 worker 的实际请求行不同')
    return result.sampled_token_ids[frame['batch_row']]


def sampler_row(frame, tensor):
    if 'batch_layout' not in frame:
        return tensor
    rows = frame['batch_layout']
    row = frame['batch_row']
    if tensor.shape[0] != len(rows) or rows[row]['internal_id'] != frame['internal_id']:
        raise ValueError('选词输入行数或成员与该次物理前向不同')
    return tensor[row:row + 1]


def publish_graph(rec):
    frame = rec.frame
    for step in rec.runner._verify_workload_steps.values():
        folder = location(state.root(), 'requests', step['internal_id'])
        record = {k: frame[k] for k in ('rank', 'graph_mode', 'padded_tokens', 'replays', 'replay_errors', 'batch_ids')}
        state.publish(folder / f"rank{rec.rank}-{step['forward_id']}.json", {**record, 'step': step, 'pid': os.getpid()})


def submit(queue, steps, execute, args, kwargs):
    from time import monotonic_ns
    previous = list(queue)
    result = execute(*args, **kwargs)
    submitted = monotonic_ns()
    try:
        pending = [next(iter(item._verify_workload_steps.values()))['forward_id']
                   for future, item, _ in previous if getattr(item, '_verify_workload_steps', None) and not future.done()]
        step = next(iter(steps.values()))
        path = location(state.root(), 'submissions', step['forward_id'])
        path.parent.mkdir(parents=True, exist_ok=True)
        state.publish(path, {'forward_id': step['forward_id'], 'submitted_ns': submitted, 'previous_pending': pending})
    except (AttributeError, KeyError, ValueError, OSError) as error:
        state.fail(state.root(), error)
    return result
