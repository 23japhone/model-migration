"""先比较同输入模块，仅为已证实超限的具体调用复测 L1。"""
from alignment.evidence import EvidenceError, bound, safe
from tensor_stage.delegation import compare
from tensor_stage.reproduction import ReplayMismatch
from token_stage.bundles import DATA_ERRORS
from . import capture, reuse


def acquire(folder, run_id, source, sources, level, targets, module_report=None):
    diagnostic = bound(source)
    match, complete = reuse.lookup(sources, diagnostic, level, targets)
    if complete:
        return match
    try:
        return fresh(folder, run_id, source, level, targets, module_report, diagnostic)
    except (EvidenceError, ReplayMismatch):
        raise
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        if match:
            sources.issues.append({'source': match[0], 'reason': safe(exc)})
            return match
        raise


def fresh(folder, run_id, source, level, targets, module_report, diagnostic):
    if 'native_request' not in diagnostic['npu_replay']:
        raise ValueError('等待绑定已验收的 NPU 单题重放服务，或补交本题已封存的采集')
    if bound(diagnostic['predictions']['npu']).get('evidence_kind') == 'synthetic':
        raise ValueError('本题 NPU 预测来自模拟，只能使用同一现场的模拟采集')
    bundle, receipt = capture.collect(folder, run_id, source, level, targets, module_report)
    reuse.verified_bundle(bundle, receipt, diagnostic, level, targets)
    return bundle, receipt


def api_case(folder, run_id, diagnostic, sources, target, module_report):
    row = {'target': target, 'localization': 'awaiting_api_evidence'}
    try:
        bundle, receipt = acquire(folder, run_id, diagnostic, sources, 'L1', [target], module_report)
        row.update(capture=bundle, capture_receipt=receipt)
        request = {'diagnostic_request': diagnostic, 'capture': bundle, 'module_report': module_report}
        from .api_history import completed
        previous = completed(sources, target, bundle, diagnostic)
        if previous:
            report, source = previous
            row['reused_api_report'] = True
        else:
            report, source = compare(folder, 'api', 'api-cpu', request)
        row.update(api_report=source, localization=localization(report))
        for key in ('failed_apis', 'uncovered_apis', 'warnings', 'uncovered'):
            row[key] = report[key]
    except EvidenceError:
        raise
    except ReplayMismatch as exc:
        row.update(reason=safe(exc), reproduction=exc.details)
    except (*DATA_ERRORS, RuntimeError, IndexError) as exc:
        row['reason'] = safe(exc)
    return row


def incident_kind(source, capture):
    diag = bound(source)
    kinds = set(diag['prediction_evidence_kind'].values()) | {bound(capture)['evidence_kind']}
    return 'synthetic' if 'synthetic' in kinds else 'runtime' if kinds == {'runtime'} else 'unspecified'


def evidence_scope(rows, result):
    measured = [row for row in rows if row.get('module_report')]
    kinds = {row['evidence_kind'] for row in measured}
    if len(kinds) == 1:
        kind = next(iter(kinds))
    else:
        kind = 'mixed' if kinds else 'unmeasured'
    if any(row['evidence_kind'] == 'runtime' and row['result'] == 'mismatch' for row in measured):
        target = 'fail'
    else:
        target = 'pass' if kind == 'runtime' and result == 'aligned' else 'not_evaluated'
    return {'evidence_kind': kind, 'target_status': target}


def localization(report):
    if report['failed_apis']:
        if all(api.get('kind')=='backend_boundary' for api in report['failed_apis']):
            return 'observed_backend_boundary_exceedance'
        return 'api_exceedance'
    if report['uncovered_apis']:
        return 'cpu_reference_unavailable'
    if report['uncovered'] or report['warnings']:
        return 'partial_api_evidence'
    return 'unresolved_after_api_checks'


def diagnose(folder, diagnostic, sources, run_id):
    row = {'result': 'awaiting_collection', 'l1': []}
    try:
        bundle, receipt = acquire(folder, run_id, diagnostic, sources, 'L0', [])
        row.update(capture=bundle, capture_receipt=receipt, result='insufficient_evidence')
        report, source = compare(folder, 'modules', 'module-cpu', {'diagnostic_request': diagnostic, 'capture': bundle})
        row.update(module_report=source, result=report['result'], uncovered=report['uncovered'],
                   failed_modules=report['failed_modules'], evidence_kind=incident_kind(diagnostic, bundle))
        for idx, target in enumerate(report['failed_modules']):
            attempt = folder / f'l1-{idx}'
            attempt.mkdir()
            row['l1'].append(api_case(attempt, run_id, diagnostic, sources, target, source))
        row['collection_pending'] = (bool(report['uncovered']) or row['result'] == 'insufficient_evidence'
                                     or any('reason' in part or part['uncovered'] for part in row['l1']))
    except EvidenceError:
        raise
    except ReplayMismatch as exc:
        row.update(result='not_reproduced', reason=safe(exc), reproduction=exc.details, collection_pending=True)
    except (*DATA_ERRORS, RuntimeError, IndexError) as exc:
        row.update(reason=safe(exc), collection_pending=True)
    return row
