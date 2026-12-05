"""按质量报告续接第三遍，把已交付的逐题证据留在客户台账中。"""
from coordination.runtime import sources
from ..invoke import execute


def compare_one(session, key, token, policy, root, evidence=(), deployment=None):
    if not token.get('token_report'):
        return {'status': 'not_triggered' if token.get('status') == 'not_triggered' else 'insufficient_evidence',
                'reason': '没有可供第三遍定位的单题 Token 比较报告', 'quality_report': token.get('quality_report')}
    quality = token['quality_report']
    request = {'schema_version': '1.0', 'quality_report': quality, 'token_report': token['token_report'],
               'tensor_alignment': policy, 'handoff': 'npu_cpu', 'evidence': list(evidence)}
    if deployment:
        request['diagnostic_capture_deployment'] = deployment
    if token.get('stage'):
        origin = sources.bound(token['stage'])
        if origin.get('token_report') != request['token_report'] or origin['inputs']['quality_report'] != quality:
            raise ValueError('二遍阶段回执与当前任务来源不同')
        if 'native_request' in origin['inputs']:
            request['native_request'] = origin['inputs']['native_request']
    elif token.get('quality_stage'):
        origin = sources.bound(token['quality_stage'])
        if origin.get('quality_report') != quality or origin.get('operation') != 'quality':
            raise ValueError('冻结的原生采集请求与质量报告不同')
        if 'native_request' in origin['inputs']:
            request['native_request'] = origin['inputs']['native_request']
    result = execute(session, key, 'vllm-precision-align', request, root, action='tensor')
    return {**{k: result[k] for k in ('status', 'alignment_status', 'comparison_result', 'target_status', 'tensor_report', 'diagnostic_requests', 'evidence_kind') if k in result},
            'stage': session.value['steps'][key]['receipt'], 'quality_report': quality, 'token_report': token['token_report']}


def token_quality(source):
    try:
        info = sources.bound(source)
    except sources.ERRORS:
        return None
    if ((info.get('task_id'), info.get('operation')) == ('vllm-precision-align', 'token')
            and isinstance(info.get('cases'), list)):
        return info.get('quality_report')
    return None


def has_first_difference(token):
    if not token.get('token_report'):
        return False
    try:
        report = sources.bound(token['token_report'])
        return (report.get('quality_report') == token['quality_report'] and
                any(case.get('result') == 'mismatch' and case.get('first_anomalous_token')
                    for case in report['cases']))
    except sources.ERRORS:
        return False


def external_tokens(quality_rows, supplied):
    """已有 Token 报告可直接随上下文交付，仍逐份绑定本轮质量报告。"""
    reports = [(source, token_quality(source)) for source in supplied.get('evidence', [])]
    rows = []
    for row in quality_rows:
        quality = row.get('report')
        choices = [source for source, origin in reports if quality and origin == quality]
        if len(choices) == 1:
            rows.append({'status': 'completed', 'quality_report': quality, 'token_report': choices[0],
                         'quality_stage': row.get('stage')})
        else:
            rows.append({'status': 'insufficient_evidence', 'quality_report': quality})
    return rows


def compare_all(session, policy, supplied, root, guarded):
    results = []
    session.value['tensor_alignment'] = results
    tokens = session.value.get('token_alignment')
    if not tokens:
        tokens = external_tokens(session.value.get('task_quality', []), supplied)
    from .continuation import capture_sources
    selected = [has_first_difference(token) for token in tokens]
    if policy is None and not any(selected):
        return
    evidence = capture_sources(session, supplied) if any(selected) else []
    session.value['token_alignment'] = tokens
    for index, token in enumerate(tokens):
        if not selected[index]:
            results.append({'status': 'not_triggered', 'quality_report': token.get('quality_report'),
                            'reason': '该范围没有已确认的双端预测首差'})
            continue
        key = f'tensor-{index}'
        row = guarded(session, key, lambda: compare_one(session, key, token, policy or {}, root, evidence,
                                                        supplied.get('diagnostic_capture_deployment')))
        results.append(row or {'status': 'blocked', 'step': key, 'quality_report': token.get('quality_report'),
                               'token_report': token.get('token_report')})
    if not tokens:
        results.append({'status': 'insufficient_evidence', 'reason': '等待任务质量报告和二遍 Token 首异常'})
    session.save()
