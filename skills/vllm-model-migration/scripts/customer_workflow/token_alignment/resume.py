"""同一质量报告可分次补齐预测包，第三遍所引用的完整 Token 报告保持原身份。"""
from coordination.runtime import sources


def prior_bundles(session, key, request):
    receipt = (session.previous or {}).get('steps', {}).get(key, {}).get('receipt')
    if not receipt:
        return []
    stage = sources.bound(receipt)
    if (stage.get('task_id'), stage.get('operation'), stage.get('status'), stage.get('run_id')) != (
            'vllm-precision-align', 'token', 'completed', session.value['run_id']):
        return []
    inputs = stage['inputs']
    if any(inputs.get(k) != request.get(k) for k in ('quality_report', 'native_request')):
        return []
    saved = list(inputs['bundles'])
    try:
        report = sources.bound(stage['token_report'])
        if report['quality_report'] != inputs['quality_report'] or report['selection'] != stage['selection']:
            return saved
        sources.bound(stage['selection'])
        for measured in report.get('npu_measurements', [report.get('npu_measurement', {})]):
            if measured.get('bundle'):
                saved.append(measured['bundle'])
    except sources.ERRORS:
        # 子报告无法复核时重新比较。冻结请求中的预测包仍由公开入口逐包验摘要。
        pass
    return saved


def exported_cases(source):
    try:
        bundle = sources.bound(source)
        if bundle.get('format') == 'token-prediction-bundle-v1' and bundle.get('hardware') == 'gpu':
            issued = bundle['source']['sha256']
            keys = {(row['subset'], row['sample_id']) for row in bundle['cases']}
            return issued, keys
    except sources.ERRORS:
        pass
    return None


def merge(current, saved):
    """新版同一冻结请求可补齐缺题，保留仍有独立题目或设备的旧包。"""
    digests = {source['sha256'] for source in current}
    delivered = [batch for source in current if (batch := exported_cases(source))]
    results = list(current)
    for source in saved:
        if source['sha256'] in digests:
            continue
        old = exported_cases(source)
        if old and any(old[0] == issued and old[1] <= keys for issued, keys in delivered):
            continue
        results.append(source)
        digests.add(source['sha256'])
    return results
