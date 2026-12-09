"""从任务质量失败报告选择样本，消费已取得的同轮 GPU/NPU 预测。"""
from functools import cache
from sys import float_info
from uuid import uuid4

from alignment.evidence import bound, now, ref, write
from alignment.request import fields, output, reference
from alignment_contract.quality_diagnosis import checked_scopes
from .bundles import index_bundles
from .comparison import aggregate, process_case
from .frozen import offer
from .transfer import inventories
from .measurement import collect_measurements
from .native import NativeScores
from .selection import case_key, failing_rows, select_rows, select_scopes


def validate(request):
    fields(request, ('schema_version', 'quality_report', 'token_alignment'), ('bundles', 'native_request', 'prior_token_stage', 'tolerance_sources'))
    if request['schema_version'] != '1.0':
        raise ValueError('Token 阶段仅支持版本 1.0')
    reference(request['quality_report'])
    if 'prior_token_stage' in request:
        reference(request['prior_token_stage'])
    policy = request['token_alignment']
    fields(policy, ('raw_logits', 'processed_scores'))
    for options in policy.values():
        fields(options, ('atol',))
        tolerance = options['atol']
        if type(tolerance) not in (int, float) or not 0 <= tolerance <= float_info.max:
            raise ValueError('Token 绝对容差必须是非负有限数值')
    if 'tolerance_sources' in request:
        fields(request['tolerance_sources'], ('raw_logits', 'processed_scores'))
        if any(item not in ('customer', 'default') for item in request['tolerance_sources'].values()):
            raise ValueError('Token 容差来源无效')
    if 'native_request' in request and not isinstance(request['native_request'], dict):
        raise ValueError('定向 NPU 评测须提供冻结的原生请求')
    sources = request.get('bundles', [])
    if not isinstance(sources, list):
        raise ValueError('bundles 须为两端证据引用数组')
    for source in sources:
        reference(source)
    return request


def run(request, work_root, run_id, action):
    source = request['quality_report']
    report = bound(source)
    scopes = checked_scopes(report)
    dataset = report['baseline']['dataset']
    if scopes is None:
        scopes = failing_rows(report)
        native = NativeScores(report, bool(scopes))
        selected = select_rows(scopes, native, source, dataset)
    else:
        native = NativeScores(report, bool(scopes))
        selected = select_scopes(scopes, native, source, dataset)
    attempt = output(work_root, run_id) / 'token' / uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    path = attempt / 'token-stage-manifest.json'
    selection = attempt / 'selection.json'
    write(selection, selected)
    manifest = {'schema_version': '1.0', 'task_id': 'vllm-precision-align', 'operation': action,
                'run_id': run_id, 'manifest': str(path), 'status': 'running', 'started_at': now(),
                'inputs': request, 'selection': ref(selection), 'selected_count': len(selected['cases'])}
    write(path, manifest)
    keys = {case_key(item) for item in selected['cases']}
    handoff = {}

    @cache
    def issued_request():
        handoff.update(offer(attempt, request, report, selected, native))
        return handoff.get('gpu_request')

    indexed, uncovered = index_bundles(request.get('bundles', []), source['sha256'], keys, issued_request)
    if any(not indexed.get(('gpu', key)) for key in keys):
        issued_request()
    measurements = collect_measurements(request, selected, manifest['selection'], indexed, attempt, run_id, native, report)
    captured_bundles = [row['bundle'] for row in measurements if row.get('bundle')]
    if captured_bundles:
        fresh, issues = index_bundles(captured_bundles, source['sha256'], keys)
        indexed.update(fresh)
        uncovered.extend(issues)
    manifest.update(handoff)
    rows = [process_case(case, index, indexed, attempt, request)
            for index, case in enumerate(selected['cases'])]
    state = aggregate(rows, selected) if scopes else 'not_triggered'
    payload = {'schema_version': '1.0', 'task_id': 'vllm-precision-align', 'operation': action,
               'quality_report': source, 'selection': manifest['selection'], 'alignment_status': state,
               'cases': rows, 'uncovered': uncovered + selected['uncovered'],
               'comparison_scope': 'provided_predictions', 'token_alignment': request['token_alignment'],
               'tolerance_sources': request.get('tolerance_sources', {}), **handoff}
    captured, issues = inventories(indexed, native.npu.get('protocol', {}).get('model_identity'))
    payload.update(inventories=captured, inventory_issues=issues)
    if measurements:
        payload['npu_measurements'] = measurements
        if len(measurements) == 1:
            payload['npu_measurement'] = measurements[0]
    result = attempt / 'token-report.json'
    write(result, payload)
    manifest.update(status='completed', success=True, alignment_status=state, token_report=ref(result),
                    finished_at=now())
    write(path, manifest)
    return 0, {**handoff, **{k: manifest[k] for k in ('task_id', 'run_id', 'status', 'manifest', 'alignment_status',
                                        'selection', 'token_report', 'selected_count')}}
