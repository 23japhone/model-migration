"""执行有限的自动重放，并为未派发的候选保留终态。"""
from math import ceil
from time import monotonic

from alignment.evidence import bound
from alignment_contract.diagnosis import CLEANUP_SECONDS, MAX_CHILD_SECONDS, POLICY, candidates
from .outcome import available_id, record


def _unstarted(rows, candidate):
    row, item, _ = candidate
    preferred = f"auto-{row['evaluation']}-{item['sample_id']}-{item['anomaly_type']}"
    rows[available_id(rows, preferred)] = row
    row['status'] = 'not_run'


def _skip(row, reason):
    row.update(status='skipped', reason=reason)


def run(request, work_root, attempt, manifest, timeout, action, invoke, save):
    started = monotonic()
    manifest['auto_diagnosis'] = dict(POLICY)
    if request.get('auto_diagnose') is False or action != 'run':
        return
    queue = candidates(manifest, bound)
    rows = manifest['tasks']['diagnoses']
    for candidate in queue:
        _unstarted(rows, candidate)
    attempted = 0
    timed_out = False
    for row, item, skip_reason in queue:
        elapsed = ceil(monotonic() - started)
        row['elapsed_seconds'] = elapsed
        remaining = POLICY['max_seconds'] - elapsed - CLEANUP_SECONDS
        reason = skip_reason or _budget_reason(attempted, remaining, timed_out)
        if reason:
            _skip(row, reason)
            continue
        attempted += 1
        child_timeout = min(timeout, remaining, MAX_CHILD_SECONDS)
        row['timeout_seconds'] = child_timeout
        record(row, invoke, (item,), work_root, manifest, child_timeout)
        timed_out = row.get('diagnostic', {}).get('type') == 'TimeoutExpired'
        save(attempt, manifest)


def _budget_reason(attempted, remaining, timed_out):
    if attempted >= POLICY['max_replays']:
        return 'count_budget'
    if remaining < 1:
        return 'time_budget'
    return 'previous_timeout' if timed_out else None
