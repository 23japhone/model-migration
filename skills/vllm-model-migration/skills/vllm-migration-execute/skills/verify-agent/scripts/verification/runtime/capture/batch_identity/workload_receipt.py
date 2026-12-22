"""从真实响应反查全部 TP 成员的连续批处理时间线。"""
from pathlib import Path

from ..adapters import state
from ..adapters.aclgraph.trace_events import location
from ..aclgraph.trace import accepted_tokens, dispatches
from ..tensors import file_ref


def layout(folder, step, worker):
    path = folder / f"layout-{worker['rank']}-{step['forward_id']}.json"
    actual = state.read(path)
    rows = actual['rows']
    ids = [r['internal_id'] for r in rows]
    if (actual['step'] != step or actual['pid'] != worker['pid'] or actual['rank'] != worker['rank']
            or sorted(ids) != sorted(step['members'])):
        raise ValueError('worker 前向布局与实际调度或 rank 身份不同')
    start = 0
    for index, row in enumerate(rows):
        end = start + len(row['input_ids'])
        if (row['batch_row'] != index or row['token_range'] != [start, end] or row['logits_index'] != end - 1
                or len(row['positions']) != end - start):
            raise ValueError('成员有效 Token 或采样行不一致')
        start = end
    return rows, file_ref(path, folder)


def trace(root, response_id, ready):
    response = state.read(location(root, 'responses', response_id))
    if response['response_id'] != response_id or response['complete'] is not True:
        raise ValueError('请求响应未完成')
    call, = response['calls']
    mapping = state.read(location(root, 'externals', call['external_id']))
    folder = location(root, 'requests', mapping['internal_id'])
    if state.read(folder / 'identity.json') != mapping or mapping['external_id'] != call['external_id']:
        raise ValueError('服务响应与引擎请求映射不一致')
    accepted = accepted_tokens(folder, call['output_ids'])
    workers = ready.get('rank_workers', [ready])
    forwards, issues = observed_forwards(root, folder, workers, accepted)
    issues.extend(check_prefix(mapping, call['output_ids'], forwards))
    return {**mapping, 'response_id': response_id, 'policy': ready['continuous_batching'], 'errors': issues,
            'output_ids': call['output_ids'], 'forwards': forwards, 'membership_changes': membership_changes(forwards),
            'shared': any(len(f['rows']) > 1 and len(f['ranks']) == len(workers) for f in forwards),
            'overlap': any(f.get('submission', {}).get('previous_pending') for f in forwards)}


def membership_changes(forwards):
    changes = []
    for previous, current in zip(forwards, forwards[1:]):
        if not previous['rows'] or not current['rows']:
            continue
        before = {r['internal_id'] for r in previous['rows']}
        after = {r['internal_id'] for r in current['rows']}
        if before != after:
            changes.append({'forward_id':current['forward_id'], 'joined':sorted(after-before), 'departed':sorted(before-after)})
    return changes


def check_prefix(mapping, outputs, forwards):
    accepted = [step['output_index'] for step in forwards if step['output_index'] is not None]
    if not outputs or accepted != list(range(len(outputs))):
        return [{'reason': '实际接受序号与调度时间线不完整'}]
    prefix = mapping['prompt_ids'] + outputs
    cursor = 0
    for step in forwards:
        target = [r for r in step['rows'] if r['internal_id'] == mapping['internal_id']]
        end = cursor + step['count']
        if (len(target) != 1 or step['position'] != cursor or target[0]['positions'] != list(range(cursor, end))
                or target[0]['input_ids'] != prefix[cursor:end]):
            return [{'forward_id': step['forward_id'], 'reason': '目标 Token 或位置无法绑定实收 prompt 与已接受前文'}]
        index = step['output_index']
        if index is not None and end != mapping['prompt_length'] + index:
            return [{'forward_id': step['forward_id'], 'reason': '采样行不属于当前接受位置'}]
        if index == len(outputs) - 1:
            break
        cursor = end
    return []


def observed_forwards(root, folder, workers, accepted):
    issues = [state.read(path) for path in folder.glob('error-*.json')]
    forwards = []
    for step in dispatches(folder):
        ranks, rows = [], None
        for worker in workers:
            try:
                observed, ref = layout(folder, step, worker)
                if rows is not None and rows != observed:
                    raise ValueError('同一前向各 rank 的实际成员布局不同')
                rows = observed
                ranks.append(ref)
            except (OSError, KeyError, TypeError, ValueError) as error:
                issues.append({'forward_id': step['forward_id'], 'rank': worker['rank'], 'reason': str(error)})
        frame = {**step, 'output_index': accepted.get(step['forward_id']), 'rows': rows or [], 'ranks': ranks}
        submission = location(root, 'submissions', step['forward_id'])
        if submission.exists():
            frame['submission'] = state.read(submission)
        forwards.append(frame)
    return forwards, issues


def lookup(request, target):
    from ....review import original_deployment
    from ..generation.token_prediction import check_scheduling
    from ..session import deployment, live, probe_directory
    try:
        declared, handoff, prep = deployment(original_deployment(request['source']))
        attempt = probe_directory(target, declared)
        root = Path(prep['config']['path']).parent
        ready = live(handoff, prep, attempt)
        scheduling = check_scheduling(root, ready, prep['expected_ranks'])
        record = trace(root, request['response_id'], ready)
        path = attempt / 'batch-trace.json'
        state.write(path, {**record, 'scheduling': scheduling, 'deployment': request['source']})
        return 0, {'status': 'completed', 'batch_trace': file_ref(path, attempt)}
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        return 3, {'status': 'blocked', 'reason': str(error)}
