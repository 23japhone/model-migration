"""核验普通精度阶段的单题定界来源、报告投影与汇总结论。"""
from pathlib import Path

from alignment_contract.diagnosis import CLEANUP_SECONDS, MAX_CHILD_SECONDS, POLICY, candidates

from .continuation import deployment_reference
from .receipts import common
from .sources import bound


def check_report(row, stage):
    source = row['receipt']
    path = Path(source['path'])
    root = Path(stage['evidence']['manifest']).parents[2] / 'three-step-demarcation'
    if path.parent.parent != root or path.name != 'demarcation-manifest.json':
        raise ValueError('定界报告不属于本阶段运行目录')
    raw = bound(source)
    common(raw, 'three-step-demarcation')
    identity = {'report_path': str(path), 'run_id': stage['run_id'], 'operation': 'run'}
    if any(raw.get(field) != expected for field, expected in identity.items()):
        raise ValueError('单题定界报告身份不符')
    if set(raw['conclusions']) != {'demarcation'}:
        raise ValueError('报告缺少单题定界结论')
    passed = raw['status'] == 'completed' and raw['conclusions']['demarcation'] == 'pass'
    if raw.get('success') is not passed:
        raise ValueError('单题定界报告状态与结论不符')
    if any(raw[field] != row.get(field) for field in ('status', 'conclusions', 'uncovered')):
        raise ValueError('单题定界台账与报告不符')
    return raw


def origin(row, key, explicit, stage):
    if key in explicit:
        return explicit[key], None
    if stage['inputs'].get('auto_diagnose') is False:
        raise ValueError('已关闭自动定界却有额外的诊断项')
    anomalies = stage['results'][row['evaluation']]['anomalies']
    index = row['anomaly_index']
    if type(index) is not int or not 0 <= index < len(anomalies):
        raise ValueError('定界项缺少对应的原始评测异常')
    return None, anomalies[index]


def check_input(raw, source, anomaly, stage):
    inputs = raw['inputs']
    if anomaly is not None:
        if inputs['service'] != anomaly['service'] or bound(inputs['badcase']) != anomaly['request']:
            raise ValueError('定界报告与评测异常样本不符')
        return
    deployment = bound(stage['tasks']['deployments'][source['deployment']]['receipt'])
    handoff = bound(deployment_reference(deployment))
    service = {'endpoint': handoff['endpoint'], 'model': handoff['model']['name']}
    if 'deployment' in inputs['service']:
        service['deployment'] = stage['tasks']['deployments'][source['deployment']]['receipt']
    if inputs['badcase'] != source['badcase'] or inputs['service'] != service:
        raise ValueError('定界报告与指定的异常请求或服务不符')


def diagnosis(row, source, anomaly, stage):
    if row.get('status') not in ('completed', 'failed', 'blocked', 'cancelled'):
        raise ValueError('定界台账缺少终态')
    outcome = row.get('conclusions', {}).get('demarcation', 'not_evaluated')
    if not row.get('receipt'):
        if (row['status'] == 'completed' or outcome != 'not_evaluated'
                or not (row.get('reason') or row.get('diagnostic'))):
            raise ValueError('定界项缺少报告或缺项原因')
        return outcome
    raw = check_report(row, stage)
    check_input(raw, source, anomaly, stage)
    if 'candidate_source' in row:
        observation = anomaly.get('observation', {}).get('response')
        if raw['inputs'].get('observation') != observation or raw['inputs']['timeout_seconds'] != row['timeout_seconds']:
            raise ValueError('定界回执与异常响应或派发时限不符')
    return outcome


def check_coverage(automatic, stage):
    expected = {(key, index) for key, result in stage['results'].items()
                for index in range(len(result.get('anomalies', [])))}
    if stage['inputs'].get('auto_diagnose') is False:
        expected.clear()
    if set(automatic) != expected or len(automatic) != len(expected):
        raise ValueError('自动定界台账与评测异常范围不一致')


def _key(row):
    return row['evaluation'], row['candidate_source'], tuple(row['anomaly_indices'])


def _observation_bound(stage, row, anomaly):
    observation = anomaly.get('observation')
    if not observation:
        return
    evaluation = stage['tasks']['evaluations'][row['evaluation']]
    files = bound(evaluation['receipt'])['detailed_report']['files']
    request, response = observation['request'], observation['response']
    if any(files.get(ref['path']) != ref['sha256'] for ref in (request, response)):
        raise ValueError('定界输入没有绑定原始评测 HTTP 摘要')
    if Path(request['path']).parent != Path(response['path']).parent or bound(request) != anomaly['request']:
        raise ValueError('原始 HTTP 请求、响应与异常样本的归属不一致')


def _scheduled(row, blocked, stage):
    limit = row.get('timeout_seconds')
    budget = POLICY['max_seconds'] - row['elapsed_seconds'] - CLEANUP_SECONDS
    if blocked or type(limit) is not int or not 1 <= limit <= min(
            budget, MAX_CHILD_SECONDS, stage['inputs'].get('timeout_seconds', 14400)):
        raise ValueError('自动定界任务超出派发条件或单次时限')


def _skipped(row, blocked):
    reason = row.get('reason')
    if row.get('receipt') or 'timeout_seconds' in row or 'conclusions' in row:
        raise ValueError('跳过的定界项不能包含重放结果')
    if blocked and reason != blocked:
        raise ValueError('未执行定界的原因与异常来源不一致')
    if not blocked and reason not in ('count_budget', 'time_budget', 'previous_timeout'):
        raise ValueError('未执行定界缺少有效原因')


def _validate_attempts(rows):
    attempted = 0
    timed_out = False
    last = 0
    for row in rows:
        if row['status'] == 'cancelled' and 'elapsed_seconds' not in row:
            continue
        elapsed = row['elapsed_seconds']
        if type(elapsed) is not int or elapsed < last:
            raise ValueError('自动定界台账时间无效')
        last = elapsed
        if row['status'] == 'skipped':
            _validate_deferral(row['reason'], attempted, timed_out, elapsed)
        elif 'timeout_seconds' in row:
            if timed_out:
                raise ValueError('前次超时后仍派发自动定界')
            attempted += 1
            timed_out = row.get('diagnostic', {}).get('type') == 'TimeoutExpired'
    if attempted > POLICY['max_replays']:
        raise ValueError('自动定界超出次数预算')


def _validate_deferral(reason, attempted, timed_out, elapsed):
    valid = {'count_budget': attempted == POLICY['max_replays'],
             'previous_timeout': timed_out,
             'time_budget': elapsed >= POLICY['max_seconds'] - CLEANUP_SECONDS}
    if not valid.get(reason, True):
        raise ValueError('自动定界延期原因与已有台账不符')


def _budget_outcome(stage, row, anomaly, blocked, cancelled):
    if row['status'] == 'skipped':
        _skipped(row, blocked)
        return None if row.get('reason') == 'superseded' else 'not_evaluated'
    if cancelled and row['status'] == 'cancelled' and 'timeout_seconds' not in row:
        return 'not_evaluated'
    _scheduled(row, blocked, stage)
    _observation_bound(stage, row, anomaly)
    return diagnosis(row, None, anomaly, stage)


def _budget_diagnoses(stage, rows, explicit):
    if stage['auto_diagnosis'] != POLICY:
        raise ValueError('自动定界策略版本或预算不符')
    expected = {_key(row): (anomaly, blocked) for row, anomaly, blocked in candidates(stage, bound)}
    outcomes = [diagnosis(rows[key], source, None, stage) for key, source in explicit.items()]
    actual = {}
    cancelled = stage.get('next_action') == 'cancelled'
    for key, row in rows.items():
        if key in explicit:
            continue
        identity = _key(row)
        if identity not in expected or identity in actual:
            raise ValueError('自动定界台账与评测异常范围不一致')
        actual[identity] = row
        outcome = _budget_outcome(stage, row, *expected[identity], cancelled)
        if outcome is not None:
            outcomes.append(outcome)
    if not cancelled and actual.keys() != expected.keys():
        raise ValueError('自动定界台账与评测异常范围不一致')
    _validate_attempts([actual[key] for key in expected if key in actual])
    return outcomes


def diagnoses(stage, verdict):
    rows = stage['tasks'].get('diagnoses', {})
    explicit = {item['id']: item for item in stage['inputs'].get('diagnoses', [])}
    if explicit.keys() - rows.keys():
        raise ValueError('显式定界台账缺失')
    if 'auto_diagnosis' in stage:
        outcomes = _budget_diagnoses(stage, rows, explicit)
    else:
        outcomes = _legacy_outcomes(stage, rows, explicit)
    default = None if 'diagnoses' in stage['tasks'] else 'not_evaluated'
    if stage['conclusions'].get('demarcation', default) != verdict(outcomes):
        raise ValueError('阶段定界结论与逐题台账不一致')


def _legacy_outcomes(stage, rows, explicit):
    outcomes = []
    automatic = []
    for key, row in rows.items():
        if not isinstance(row, dict):
            raise ValueError('定界台账条目须为对象')
        source, anomaly = origin(row, key, explicit, stage)
        if anomaly is not None:
            automatic.append((row['evaluation'], row['anomaly_index']))
        outcomes.append(diagnosis(row, source, anomaly, stage))
    if 'diagnoses' in stage['tasks'] and stage.get('next_action') != 'cancelled':
        check_coverage(automatic, stage)
    return outcomes
