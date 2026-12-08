"""补交预测或调整诊断容差时，沿用首轮普通评测与已发布的交付。"""
from copy import deepcopy

from coordination.runtime import sources
from ..state import identity
from . import stage


def capture_source(source):
    data = sources.bound(source)
    return (data.get('format') == 'npu-cpu-capture-v1' or
            (data.get('task_id'), data.get('operation')) == ('verify-agent-plus', 'npu-cpu-capture'))


def capture_sources(session, supplied):
    result = []
    for source in supplied.get('evidence', []):
        try:
            if capture_source(source):
                result.append(source)
        except sources.ERRORS:
            continue
    for row in (getattr(session, 'previous', None) or {}).get('tensor_alignment', []):
        if row.get('tensor_report'):
            result.append(row['tensor_report'])
    return result


def needs_replay(previous):
    for row in previous.get('tensor_alignment', []):
        try:
            if row.get('tensor_report') and any(case.get('diagnostic_request') or case.get('collection_pending') or
                    case.get('result') == 'awaiting_collection' for case in sources.bound(row['tensor_report'])['cases']):
                return True
        except sources.ERRORS:
            continue
    return False


def context_identity(supplied):
    return identity({k: v for k, v in supplied.items() if k not in ('evidence', 'task_source','diagnostic_capture_deployment')})


def has_bound_token(previous):
    reports = [row['report'] for row in previous.get('task_quality', []) if row.get('report')]
    return any(row.get('quality_report') in reports and stage.token_quality(row['token_report']) == row['quality_report']
               for row in previous.get('token_alignment', []) if row.get('token_report'))


def added_evidence(previous, supplied):
    known = previous.get('tensor_context_evidence', [])
    return [item for item in supplied['evidence'] if item not in known]


def prediction_change(previous, task, supplied):
    old = previous.get('declared_inputs', previous['inputs'])['accuracy']
    return (old.get('token_alignment') != task['accuracy'].get('token_alignment') or
            any(sources.bound(source).get('format') == 'token-prediction-bundle-v1'
                for source in added_evidence(previous, supplied)))


def can_resume(previous, task, supplied):
    old = previous.get('declared_inputs', previous['inputs'])['accuracy']
    if previous.get('status') not in ('blocked', 'completed'):
        return False
    if previous.get('tensor_context_identity') != context_identity(supplied):
        return False
    if not handoff_only(previous, supplied):
        return False
    if prediction_change(previous, task, supplied) or any(
            row.get('alignment_status') == 'simulated' for row in previous.get('token_alignment', [])):
        return any(row.get('report') for row in previous.get('task_quality', []))
    return (has_bound_token(previous) and (old.get('tensor_alignment') != task['accuracy'].get('tensor_alignment')
            or previous.get('diagnostic_capture_deployment')!=supplied.get('diagnostic_capture_deployment')
            or bool(added_evidence(previous, supplied)) or needs_replay(previous)))


def handoff_only(old, supplied):
    for source in added_evidence(old, supplied):
        try:
            if sources.bound(source).get('format') != 'token-prediction-bundle-v1' and not capture_source(source):
                return False
        except sources.ERRORS:
            return False
    return True


def verify_quality(entries):
    for row in entries:
        if row.get('report'):
            report = sources.bound(row['report'])
            for ref in report.get('evidence', {}).get('ordinary_sources', {}).values():
                sources.bound(ref)


def check_delivery(old):
    delivery = sources.bound(old['steps']['delivery']['receipt'])
    if delivery['status'] != 'ready' or delivery['deliverables'] != old['deliverables']:
        raise ValueError('已发布的三文件交付与客户回执不一致')
    for source in delivery['deliverables'].values():
        sources.bound(source)


def resume(session, task, supplied, work_root, guarded):
    session.value['tensor_context_evidence'] = supplied.get('evidence', [])
    session.value['tensor_context_identity'] = context_identity(supplied)
    if 'diagnostic_capture_deployment' in supplied:
        session.value['diagnostic_capture_deployment'] = supplied['diagnostic_capture_deployment']
    if session.tensor_handoff is not True:
        return None
    old = session.previous
    if old['status'] == 'completed':
        check_delivery(old)
    for field in ('task_quality', 'token_alignment', 'effective_inputs', 'delivery_supported', 'evaluation_jobs'):
        if field in old:
            session.value[field] = deepcopy(old[field])
    verify_quality(session.value.get('task_quality', []))
    if 'effective_inputs' in session.value:
        effective = session.value['effective_inputs']['accuracy']
        for field in ('token_alignment', 'tensor_alignment'):
            effective.pop(field, None)
            if field in task['accuracy']:
                effective[field] = deepcopy(task['accuracy'][field])
    if prediction_change(old, task, supplied):
        from ..token_alignment import stage as predictions
        predictions.compare_all(session, task['accuracy'].get('token_alignment'), supplied, work_root, guarded)
    stage.compare_all(session, task['accuracy'].get('tensor_alignment'), supplied, work_root, guarded)
    details = {key: old[key] for key in ('deliverables', 'export_manifest', 'next_action', 'diagnostic', 'uncovered')
               if key in old}
    return session.finish(old['status'], **details)
