"""同一实物与调用的原生 acc_check 判据独立于 L0 浮点容差。"""
from alignment.evidence import bound, safe
from token_stage.bundles import DATA_ERRORS
from .reuse import rows, verify_files


def reports(sources, target, capture):
    for _, stage in sources.items:
        if (stage.get('task_id'), stage.get('operation')) != ('vllm-precision-align', 'tensor'):
            continue
        for case in rows(stage, 'cases'):
            for part in rows(case, 'l1'):
                if (part.get('target'), part.get('capture')) == (target, capture) and part.get('api_report'):
                    yield part['api_report']


def completed(sources, target, capture, diagnostic=None):
    for source in reports(sources, target, capture):
        try:
            api = bound(source)
            if (api['format'], api['task_id'], api['operation'], api['status'], api['capture']) != (
                    'npu-cpu-api-report-v1', 'vllm-precision-compare', 'api-cpu', 'completed', capture):
                continue
            if 'graph_trace' in bound(capture) and (not diagnostic or
                    bound(api['diagnostic_request'])['tensor_tolerances'] != bound(diagnostic)['tensor_tolerances']):
                continue
            old = bound(api['module_report'])
            if target not in old['failed_modules'] or old['diagnostic_request'] != api['diagnostic_request']:
                continue
            if api['uncovered'] or not api['modules']:
                continue
            verify_files(bound(capture)['modules'])
            verify_files(api)
            return api, source
        except DATA_ERRORS as error:
            sources.issues.append({'source': source, 'reason': safe(error)})
    return None
