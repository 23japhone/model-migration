"""自动定界台账的候选来源和请求去重规则，供编排与验收复用。"""
import hashlib
import json

from .output_anomaly import strong_signals

POLICY = {'version': 1, 'max_replays': 3, 'max_seconds': 180}
MAX_CHILD_SECONDS = 120
CLEANUP_SECONDS = 5


def _identity(anomaly):
    payload = [anomaly['sample_id'], anomaly['request'], anomaly['service']]
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _archive_reason(screen):
    tasks = screen.get('tasks', [])
    if not screen.get('gap') and tasks and all(row['gap'] is None and row['checked'] == row['expected']
                                               for row in tasks):
        return 'superseded'
    return 'rescreen_incomplete'


def selected_sources(result, evaluation, read):
    original = result.get('anomalies', [])
    reference = evaluation.get('revalidation')
    if reference is not None:
        report = read(reference)
        screen = report.get('detailed_report', {}).get('anomaly_screen', {})
        if screen.get('version') == 1:
            yield 'evaluation', original, _archive_reason(screen)
            yield 'revalidation', report.get('anomalies', []), None
            return
    yield 'evaluation', original, None


def _preferred(anomaly):
    evidence = anomaly.get('observation', {})
    return (anomaly['anomaly_type'] == 'garbage_output' and bool(evidence.get('response'))
            and bool(strong_signals(evidence)))


def _priority(anomaly):
    if _preferred(anomaly):
        return 0
    return 2 if anomaly['anomaly_type'] == 'garbage_output' else 1


def _groups(items):
    grouped = {}
    for index, item in enumerate(items):
        identity = _identity(item)
        indices, first = grouped.get(identity, ([], item))
        indices.append(index)
        preferred = item if _priority(item) < _priority(first) else first
        grouped[identity] = indices, preferred
    return grouped.values()


def _skip_reason(evaluation, anomaly, superseded):
    if superseded:
        return superseded
    if evaluation.get('status', 'completed') != 'completed':
        return 'evaluation_invalid'
    if not anomaly['request'].get('messages'):
        return 'request_not_chat'
    if anomaly['anomaly_type'] == 'garbage_output' and not _preferred(anomaly):
        return 'unverified_observation'
    return None


def candidates(stage, read):
    if stage.get('operation', 'run') != 'run' or stage.get('inputs', {}).get('auto_diagnose') is False:
        return []
    queue = []
    for key, result in stage['results'].items():
        evaluation = stage['tasks']['evaluations'].get(key)
        if evaluation is None:
            continue
        for source, anomalies, superseded in selected_sources(result, evaluation, read):
            for indices, item in _groups(anomalies):
                row = {'evaluation': key, 'candidate_source': source, 'anomaly_indices': indices}
                queue.append((row, item, _skip_reason(evaluation, item, superseded)))
    return sorted(queue, key=lambda candidate: _priority(candidate[1]))
