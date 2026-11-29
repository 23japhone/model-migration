"""按题目现场、来源和调用身份复用已封存的采集，每次用当前容差重算。"""
from alignment.evidence import bound, digest, safe
from token_stage.bundles import DATA_ERRORS

FORMAT = 'npu-cpu-capture-v1'
TARGET_KEYS = ('module_path', 'occurrence', 'rank', 'input_sha256')


def target_key(target):
    return tuple(target[k] for k in TARGET_KEYS)


def same_incident(left, right):
    return all(left.get(k) == right.get(k) for k in left.keys() | right.keys() if k != 'tensor_tolerances') and (
        {k: v for k, v in left['tensor_tolerances'].items() if k != 'floating_overrides'} ==
        {k: v for k, v in right['tensor_tolerances'].items() if k != 'floating_overrides'})


def verified_bundle(source, receipt, diagnostic, level, targets):
    capture = bound(source)
    if capture.get('format') != FORMAT or capture.get('level') != level:
        raise ValueError('采集包层级或版本不符')
    if not same_incident(bound(capture['diagnostic_request']), diagnostic):
        raise ValueError('采集包属于不同首差或模型')
    if [target_key(t) for t in capture['targets']] != [target_key(t) for t in targets]:
        raise ValueError('采集 API 范围与当前异常模块调用不同')
    if any(capture[k] != diagnostic[k] for k in ('case', 'phase', 'position', 'prefix_token_ids', 'model_identity')):
        raise ValueError('采集现场与冻结诊断不同')
    reproduction = capture['reproduction']
    if (reproduction['status'], reproduction['original'], reproduction['position']) != (
            'reproduced', diagnostic['predictions']['npu'], diagnostic['position']):
        raise ValueError('采集缺少同一目标步的复现证据')
    verify_receipt(capture, receipt, source, level)
    return capture


def verify_receipt(capture, receipt, source, level):
    if capture['evidence_kind'] == 'synthetic' and receipt is None:
        return capture
    if capture['evidence_kind'] != 'runtime' or not receipt:
        raise ValueError('实测采集缺少 verify-agent-plus 封存回执')
    measured = bound(receipt)
    if (measured.get('task_id'), measured.get('operation'), measured.get('status'), measured.get('success'),
            measured['evidence']['capture']) != ('verify-agent-plus', 'npu-cpu-capture', 'completed', True, source):
        raise ValueError('采集原件与测量回执不同')
    if (measured['inputs']['diagnostic_request'], measured['inputs']['level'], measured['inputs']['targets']) != (
            capture['diagnostic_request'], level, capture['targets']):
        raise ValueError('采集回执与封存的请求、范围不同')


def previous_reports(stage, run_id, quality, token):
    """仅复用同一运行、同一上游报告链的终态产物。"""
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
                if source and bound(source) == diagnostic:
                    return source
            except DATA_ERRORS as exc:
                sources.issues.append({'source': source, 'reason': safe(exc)})
    return None


def candidates(sources):
    for source, data in sources.items:
        if data.get('task_id') == 'verify-agent-plus' and data.get('operation') == 'npu-cpu-capture':
            if data.get('evidence', {}).get('capture'):
                yield data['evidence']['capture'], source
        elif data.get('format') == FORMAT and data.get('evidence_kind') == 'synthetic':
            yield source, None
        elif data.get('task_id') == 'vllm-precision-align' and data.get('operation') == 'tensor':
            for row in rows(data, 'cases'):
                for part in (row, *rows(row, 'l1')):
                    if isinstance(part.get('capture'), dict):
                        yield part['capture'], part.get('capture_receipt')


def verify_files(value):
    if isinstance(value, dict):
        path = value.get('path')
        if isinstance(path, str) and path.startswith('/') and 'sha256' in value and digest(path) != value['sha256']:
            raise ValueError('已封存文件摘要变化')
        for child in value.values():
            verify_files(child)
    elif isinstance(value, list):
        for child in value:
            verify_files(child)


def lookup(sources, diag, level, targets):
    partial = None
    for source, receipt in candidates(sources):
        try:
            data = bound(source)
            if (data.get('level'), data.get('case'), data.get('targets')) != (level, diag['case'], targets):
                continue
            verified_bundle(source, receipt, diag, level, targets)
            partial = source, receipt
            verify_files(data['modules'])
            if data['modules'] and not data['uncovered']:
                return (source, receipt), True
        except DATA_ERRORS as error:
            sources.issues.append({'source': source, 'reason': safe(error)})
    return partial, False
