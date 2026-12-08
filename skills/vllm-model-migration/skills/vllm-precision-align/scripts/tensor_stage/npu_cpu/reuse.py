"""从同一上游报告链追溯已签发的单题诊断请求。"""
from alignment.evidence import bound, safe
from token_stage.bundles import DATA_ERRORS

def previous_reports(stage, run_id, quality, token):
    """读取同一运行的历史阶段报告，以便定位诊断请求。"""
    from alignment.evidence import read
    for path in sorted(stage.glob('*/tensor-stage-manifest.json'), key=lambda item: item.stat().st_mtime_ns, reverse=True):
        try:
            record = read(path)
            inputs = record['inputs']
            if (record.get('status'), record.get('run_id'), inputs.get('quality_report'), inputs.get('token_report')) == (
                    'completed', run_id, quality, token) and inputs.get('handoff') == 'npu_cpu':
                yield record['tensor_report']
        except DATA_ERRORS:
            continue


def rows(value, field):
    items = value.get(field)
    if isinstance(items, list):
        yield from (item for item in items if isinstance(item, dict))


def issued_request(sources, diagnostic):
    for _, stage in sources.items:
        if (stage.get('task_id'), stage.get('operation'), stage.get('token_report')) != (
                'vllm-precision-align', 'tensor', diagnostic['token_report']):
            continue
        for case in rows(stage, 'cases'):
            source = case.get('diagnostic_request')
            try:
                if source and {k: v for k, v in bound(source).items() if k != 'prediction_evidence_kind'} == diagnostic:
                    return source
            except DATA_ERRORS as exc:
                sources.issues.append({'source': source, 'reason': safe(exc)})
    return None
