"""先比较同输入模块，仅为已证实超限的具体调用复测 L1。"""
import hashlib
import secrets

from alignment.evidence import EvidenceError, bound, safe
from tensor_stage.delegation import compare
from tensor_stage.reproduction import ReplayMismatch
from token_stage.bundles import DATA_ERRORS
from . import capture


def acquire(folder, run_id, source, level, targets, module_report=None, attempt_id=None):
    diagnostic = bound(source)
    if 'native_request' not in diagnostic['npu_replay']:
        raise ValueError('需要已验收的 NPU 单题重放服务以重新采集本次前向')
    return capture.collect(folder, run_id, source, level, targets, module_report, attempt_id)


def api_case(folder, run_id, diagnostic, targets, module_report):
    row = {'target': targets[0], 'localization': 'awaiting_api_evidence'}
    if len(targets) > 1:
        row['targets'] = targets
    try:
        bundle, receipt = acquire(folder, run_id, diagnostic, 'L1', targets, module_report)
        row.update(capture=bundle, capture_receipt=receipt)
        request = {'diagnostic_request': diagnostic, 'capture': bundle, 'module_report': module_report}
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


def api_targets(report):
    """Capture an observed W8A8 collective once, with each failed rank still identified."""
    grouped = {(row['module_path'],row['occurrence']) for row in report['modules']
               if row.get('result') == 'fail' and 'collective' in row.get('failure_boundaries', ())}
    batches = {}
    for pos, target in enumerate(report['failed_modules']):
        group = (target['module_path'],target['occurrence'])
        batches.setdefault(group if group in grouped else pos, []).append(target)
    return batches.values()


def diagnose(folder, diagnostic, run_id):
    row = {'result': 'awaiting_collection', 'l1': []}
    try:
        secret = secrets.token_hex(32)
        attempt_id = hashlib.sha256(secret.encode()).hexdigest()
        bundle, receipt = acquire(folder, run_id, diagnostic, 'L0', [], attempt_id=attempt_id)
        row.update(capture=bundle, capture_receipt=receipt, result='insufficient_evidence', cpu_status='blocked')
        report, source = compare(folder, 'modules', 'module-cpu', {'diagnostic_request': diagnostic, 'capture': bundle},
                                 live={'secret': secret, 'receipt': receipt})
        row.update(cpu_status='completed', module_report=source, result=report['result'], uncovered=report['uncovered'],
                   failed_modules=report['failed_modules'])
        for idx, targets in enumerate(api_targets(report)):
            attempt = folder / f'l1-{idx}'
            attempt.mkdir()
            row['l1'].append(api_case(attempt, run_id, diagnostic, targets, source))
        row['collection_pending'] = (bool(report['uncovered']) or row['result'] == 'insufficient_evidence'
                                     or any('reason' in part or part['uncovered'] for part in row['l1']))
    except EvidenceError:
        raise
    except ReplayMismatch as exc:
        row.update(result='not_reproduced', reason=safe(exc), reproduction=exc.details, collection_pending=True)
    except (*DATA_ERRORS, RuntimeError, IndexError) as exc:
        row.update(reason=safe(exc), collection_pending='capture' not in row)
    return row
