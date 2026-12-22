"""将真实 HTTP 完成项、引擎接受记录和各 rank 的图回放绑定为可复核回执。"""
from pathlib import Path
import re

from ..adapters import state
from ..adapters.aclgraph.trace_events import location
from ..tensors import file_ref
from .receipt import verified_replays


def validate_lookup(request):
    from .... import request as schema
    schema.fields(request, ['operation','source','response_id'])
    value = request['response_id']
    if not isinstance(value, str) or not 0 < len(value) <= 512:
        raise ValueError('graph-trace 需要实际 HTTP 响应 ID')


def rank_forward(root, folder, step, member, history):
    fid = step['forward_id']
    path = folder / f"rank{member['rank']}-{fid}.json"
    frame = state.read(path)
    if (frame['step'] != step or frame['rank'] != member['rank'] or frame['pid'] != member['pid']
            or set(frame['batch_ids']) != set(step.get('members', [step['internal_id']]))
            or len(set(frame['batch_ids'])) != len(frame['batch_ids']) or frame['padded_tokens'] < step['count']):
        raise ValueError('图重放与实际 rank、请求行或广播调度不符')
    mode = frame['graph_mode']
    if frame['replay_errors'] or mode != member['graph']['requested_mode']:
        raise ValueError(f"rank{member['rank']} {fid} 实际模式 {mode}: {frame['replay_errors']}")
    verified_replays(root, {**frame,'phase':step['phase']}, member, *history)
    return {'rank':member['rank'], 'mode':mode, 'replays':frame['replays'], 'source':file_ref(path, folder)}


def accepted_tokens(folder, tokens):
    accepted = {}
    for i, token in enumerate(tokens):
        record = state.read(folder / f'accepted-{i}.json')
        if record['token_id'] != token or record['forward_id'] in accepted:
            raise ValueError('HTTP 返回与实际接受结果不符')
        accepted[record['forward_id']] = i
    if len(list(folder.glob('accepted-*.json'))) != len(tokens):
        raise ValueError('实际接受记录与输出 Token 数不同')
    return accepted


def dispatches(folder):
    steps = []
    for path in folder.glob('dispatch-*.json'):
        step = state.read(path)
        fid = step['forward_id']
        if not re.fullmatch('[a-f0-9]{32}', fid) or path.name != f'dispatch-{fid}.json':
            raise ValueError('调度文件与实际前向身份不一致')
        steps.append(step)
    return sorted(steps, key=lambda x:x['position'])


def assemble(folder, internal_id, tokens, ready, root, *, issues=None):
    if not tokens or list(folder.glob('error-*.json')):
        raise ValueError('请求缺少生成 Token 或采集发生错误')
    accepted = accepted_tokens(folder, tokens)
    workers = ready.get('rank_workers', [ready])
    histories = [({}, {}) for _ in workers]
    steps = dispatches(folder)
    position, outputs, rows = 0, 0, []
    for step in steps:
        if (step['internal_id'] != internal_id or step['position'] != position or step['count'] <= 0
                or step['output_index'] != outputs):
            raise ValueError('请求的调度区间、顺序或输出位置不连续')
        index = accepted.get(step['forward_id'])
        if index is not None and index != outputs:
            raise ValueError('接受的 Token 与调度顺序不同')
        after_stop = outputs == len(tokens)
        rank_errors = [] if after_stop else issues
        ranks = [checked_rank(root, folder, step, w, h, rank_errors) for w,h in zip(workers,histories)]
        rows.append({**step, 'output_index':index, 'ranks':ranks, 'after_last_accepted':after_stop})
        position += step['count']
        outputs += index is not None
    if outputs != len(tokens):
        raise ValueError('存在未绑定图重放的生成 Token')
    return rows


def checked_rank(root, folder, step, member, history, issues):
    try:
        return rank_forward(root, folder, step, member, history)
    except (ValueError, OSError, KeyError, TypeError) as error:
        if issues is None:
            raise
        detail = {'rank':member['rank'], 'forward_id':step['forward_id'], 'reason':str(error)}
        issues.append(detail)
        path = folder / f"rank{member['rank']}-{step['forward_id']}.json"
        frame = state.read(path) if path.exists() else {}
        return {**detail, 'mode':frame.get('graph_mode'), 'replays':frame.get('replays', [])}


def read_trace(root, response_id, ready, scheduling):
    response = state.read(location(root, 'responses', response_id))
    if response.get('response_id') != response_id or len(response.get('calls', [])) != 1:
        raise ValueError('HTTP 响应未唯一绑定实际引擎请求')
    if response.get('complete') is False:
        raise ValueError('SSE 缺少完整终止事件或事件响应 ID 发生变化')
    call, = response['calls']
    mapping = state.read(location(root, 'externals', call['external_id']))
    folder = location(root, 'requests', mapping['internal_id'])
    if mapping != state.read(folder / 'identity.json') or mapping['external_id'] != call['external_id']:
        raise ValueError('HTTP 完成项与实际输入身份不一致')
    tokens = call['output_ids']
    issues = []
    rows = assemble(folder, mapping['internal_id'], tokens, ready, root, issues=issues)
    last, = [row for row in rows if row['output_index'] == len(tokens) - 1]
    if last['position'] + last['count'] != mapping['prompt_length'] + len(tokens) - 1:
        raise ValueError('图调度位置与实际 prompt 长度及生成步数不一致')
    from ..parallel.topology import device_identity
    members = [device_identity(w) for w in ready.get('rank_workers', [ready])]
    return {'worker_identities':members, 'status':'incomplete' if issues else 'completed', 'errors':issues, 'response_id':response_id, **mapping, 'output_ids':tokens,
            'finish_reason':call['finish_reason'], 'stop_trigger':call.get('stop_trigger'),
            'requested_mode':ready['graph']['requested_mode'], 'tp_size':len(scheduling['workers']),
            'scheduling':scheduling, 'forwards':rows}


def seal_trace(folder, ready, expected_tokens=None):
    from ..generation.token_prediction import check_scheduling
    root = folder.parent
    workers = ready.get('rank_workers', [ready])
    scheduling = check_scheduling(root, ready, len(workers))
    response_id = state.read(folder / 'frontend.json')['response_id']
    record = read_trace(root, response_id, ready, scheduling)
    if record['status'] != 'completed' or expected_tokens is not None and record['output_ids'] != expected_tokens:
        raise ValueError('原图预测的接受序列或 rank 回放不完整：'+str(record['errors']))
    path = folder / 'graph-trace.json'
    state.write(path, record)
    return file_ref(path, folder)


def lookup(request, target):
    from ....review import original_deployment
    from ..generation.token_prediction import check_scheduling
    from ..session import deployment, live, probe_directory
    try:
        declared, handoff, prep = deployment(original_deployment(request['source']))
        if not prep.get('graph'):
            raise ValueError('服务没有准备 ACLGraph 轨迹')
        attempt = probe_directory(target, declared)
        ready = live(handoff, prep, attempt)
        root = Path(prep['config']['path']).parent
        scheduling = check_scheduling(root, ready, prep['expected_ranks'])
        record = read_trace(root, request['response_id'], ready, scheduling)
        record['deployment'] = request['source']
        path = attempt / 'graph-trace.json'
        state.write(path, record)
        from coordination.runtime.graph_trace import observation
        trace = file_ref(path,attempt)
        proof = attempt / 'graph-observation.json'
        state.write(proof, observation(record, trace))
        result = {'status':record['status'], 'requested_mode':record['requested_mode'],
                  'token_count':len(record['output_ids']), 'graph_trace':trace, 'graph_observation':file_ref(proof,attempt)}
        return (0 if record['status'] == 'completed' else 3), result
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as error:
        return 3, {'status':'blocked','reason':str(error)}
