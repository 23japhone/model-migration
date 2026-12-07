"""两个精度任务共用的 verify-agent 图回执查询及逐请求投影。"""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from migration_contracts.graph_mode import MODES, declared
from skill_paths import skill_root
from . import sources

GENERATE = {'/v1/chat/completions', '/v1/completions'}


def target(reference, endpoint=None):
    report = sources.bound(reference)
    if report.get('operation') == 'review':
        report = sources.bound(report['inputs']['source'])
    service = report['inputs']['service']
    if endpoint and service['endpoint'].rstrip('/') != endpoint.rstrip('/'):
        raise ValueError('服务端点与图部署来源不同')
    mode = declared(service.get('command', []))
    if mode in MODES:
        return {'requested_mode': mode, 'deployment': reference}


def classify(trace, complete):
    expected = trace['requested_mode']
    size = trace['tp_size']
    if expected not in MODES or type(size) is not int or size < 1:
        raise ValueError('图回执模式或 TP 无效')
    complete = complete and trace.get('status') == 'completed' and not trace.get('errors')
    forwards = trace['forwards']
    generating = [frame for frame in forwards if not frame.get('after_last_accepted')]
    for frame in generating:
        ranks = frame['ranks']
        if any(observed_fallback(rank.get('mode'), expected) for rank in ranks):
            return 'fallback'
        if not all_ranks_replayed(ranks, size, expected):
            complete = False
    return 'verified' if complete and generating else 'partial'


def observed_fallback(mode, expected):
    return mode in ('NONE', 'eager', 'EAGER', 'FULL_DECODE_ONLY', 'FULL_AND_PIECEWISE', *MODES) and mode != expected


def all_ranks_replayed(ranks, size, mode):
    if sorted(rank['rank'] for rank in ranks) != list(range(size)):
        return False
    for rank in ranks:
        replays = rank.get('replays')
        if rank.get('mode') != mode or not isinstance(replays, list) or not replays:
            return False
        if mode == 'FULL' and len(replays) != 1:
            return False
    return True


def observation(trace, reference):
    keys = ('response_id', 'requested_mode', 'deployment')
    return {**{k: trace[k] for k in keys}, 'trace': reference,
            'status': classify(trace, trace['status'] == 'completed')}


def check_observation(proof, trace, scope, identifier):
    from coordination.request import reference
    from task_assets import sha256
    summary = sources.bound(proof)
    expected = {'trace': trace, 'requested_mode': scope['requested_mode'],
                'deployment': scope['deployment'], 'response_id': identifier}
    if any(summary.get(k) != v for k, v in expected.items()) or summary['status'] not in ('verified', 'fallback', 'partial'):
        raise ValueError('图覆盖结论与原始轨迹、模式或服务响应不一致')
    reference(trace)
    path = Path(trace['path'])
    if path.resolve() != path or sha256(path) != trace['sha256']:
        raise ValueError('逐前向图轨迹已变化')
    return summary['status']


def read(scope, response_id, folder):
    if scope and scope.get('observation_error'):
        return {'status': 'missing', 'reason': scope['observation_error']}
    if not scope:
        return {'status': 'missing', 'reason': '无可核验的图部署来源'}
    try:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        key = uuid4().hex
        request = {'operation': 'graph-trace', 'source': scope['deployment'], 'response_id': response_id}
        path = folder / (key + '.json')
        path.write_text(json.dumps(request), encoding='utf-8')
        cli = skill_root('verify-agent') / 'scripts/verify.py'
        args = [sys.executable, '-B', str(cli), '--action', 'capture-session', '--request', str(path),
                '--work-root', str(folder), '--run-id', key]
        result = subprocess.run(args, capture_output=True, timeout=900)
        value = sources.parse(result.stdout)
        if not value.get('graph_trace'):
            return {'status': 'missing', 'reason': value.get('reason', '部署未交付逐前向回执')}
        if value.get('graph_observation'):
            ref, proof = value['graph_trace'], value['graph_observation']
            status = check_observation(proof, ref, scope, response_id)
            if status == 'verified' and (result.returncode or value.get('status') != 'completed'):
                raise ValueError('逐请求轨迹与查询终态不同')
            return {'status': status, 'trace': ref, 'observation': proof}
        trace = sources.bound(value['graph_trace'])
        expected = (response_id, scope['requested_mode'], scope['deployment'])
        if (trace.get('response_id'), trace.get('requested_mode'), trace.get('deployment')) != expected:
            raise ValueError('图回执与生成响应或申请模式不一致')
        status = classify(trace, result.returncode == 0 and value.get('status') == 'completed')
        dest = folder / (key + '-trace.json')
        dest.write_text(json.dumps(trace, ensure_ascii=False), encoding='utf-8')
        return {'status': status, 'trace': sources.ref(dest), 'source_trace': value['graph_trace']}
    except (KeyError, TypeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        return {'status': 'missing', 'reason': str(exc)}


def recheck(row, scope):
    if row.get('status') == 'verified' and not row.get('trace'):
        return {**row, 'status': 'missing', 'reason': '缺少该响应的图轨迹引用'}
    if 'trace' in row:
        try:
            if row.get('observation'):
                status = check_observation(row['observation'], row['trace'], scope, row['response_id'])
                if row['status'] != status:
                    raise ValueError('历史覆盖结论已变化')
                return row
            trace = sources.bound(row['trace'])
            expected = (row['response_id'], scope['requested_mode'], scope['deployment'])
            if (trace['response_id'], trace['requested_mode'], trace['deployment']) != expected:
                raise ValueError('历史图回执的响应或部署不符')
            if row['status'] == 'verified':
                return {**row, 'status': classify(trace, True)}
        except (KeyError, ValueError, TypeError, OSError) as error:
            return {**row, 'status': 'missing', 'reason': str(error)}
    return row


def summarize(ledger, lookup):
    ledger = list(ledger)
    ids = Counter(row['response_id'] for row in ledger
                  if row.get('route') in GENERATE and isinstance(row.get('response_id'), str))
    rows = []
    for attempt, row in enumerate(ledger):
        item = {k: row[k] for k in ('route','response_id','sample_id','subset','http_status','identity_error','scored_response') if k in row}
        identifier = item.get('response_id')
        if item.get('route') not in GENERATE:
            outcome = {'status': 'not_applicable'}
        elif row.get('identity_error'):
            outcome = {'status': 'missing', 'reason': row['identity_error']}
        elif not isinstance(identifier, str) or not identifier or ids[identifier] != 1:
            outcome = {'status': 'missing', 'reason': '缺少唯一服务响应 ID'}
        else:
            outcome = lookup(identifier)
        rows.append({**item, 'attempt': attempt, **outcome})
    return {'requests': rows, 'counts': count_statuses(rows)}


def count_statuses(rows):
    counts = Counter(item['status'] for item in rows)
    return {k: counts[k] for k in ('verified','partial','fallback','missing')}
