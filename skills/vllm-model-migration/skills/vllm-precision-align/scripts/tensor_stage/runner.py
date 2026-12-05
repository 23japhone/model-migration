"""张量与算子对齐阶段的输入、独立尝试及业务状态汇总。"""
from sys import float_info
from uuid import uuid4

from alignment.evidence import now, ref, write
from alignment.request import fields, output, reference, roots
from token_stage.selection import case_key
from .cases import process
from .scope import Sources
from .targets import upstream


def validate(request):
    fields(request, ('schema_version','quality_report','token_report','evidence'), ('native_request','tensor_alignment','handoff','diagnostic_request','diagnostic_capture_deployment'))
    if request['schema_version'] != '1.0' or not isinstance(request['evidence'], list):
        raise ValueError('张量对齐需要 1.0 版请求与证据列表')
    for source in (request['quality_report'], request['token_report'], *request['evidence']):
        reference(source)
    if 'native_request' in request and not isinstance(request['native_request'], dict):
        raise ValueError('原生复测请求无效')
    if 'handoff' in request and request['handoff'] != 'npu_cpu':
        raise ValueError('未知的张量诊断交接')
    if 'diagnostic_capture_deployment' in request:
        reference(request['diagnostic_capture_deployment'])
    if 'diagnostic_request' in request:
        reference(request['diagnostic_request'])
        if request.get('handoff') != 'npu_cpu':
            raise ValueError('逐题诊断请求须使用 NPU/CPU 采集')
    validate_policy(request.get('tensor_alignment', {}))
    return request


def validate_policy(policy):
    if not isinstance(policy, dict) or policy.keys() - {'atol','rtol'}:
        raise ValueError('张量容差仅接受 atol、rtol')
    if any(type(value) not in (int,float) or not 0 <= value <= float_info.max for value in policy.values()):
        raise ValueError('张量容差必须为有限非负数值')


def aggregate(rows):
    states = {row['result'] for row in rows} - {'not_triggered'}
    if not states:
        return 'not_triggered'
    if 'mismatch' in states:
        return 'mismatch'
    if 'awaiting_collection' in states:
        return 'awaiting_collection'
    return 'aligned' if states == {'aligned'} else 'insufficient_evidence'


def target_status(result):
    return {'aligned': 'pass', 'mismatch': 'fail'}.get(result, 'not_evaluated')


def prepare_cases(context, token, selected, folder):
    case_runner = process
    if context['request'].get('handoff') == 'npu_cpu':
        from .diagnostic import prepare_case
        case_runner = prepare_case
    rows = []
    for index, original in enumerate(token['cases']):
        case_dir = folder / f'case-{index}'
        case_dir.mkdir()
        rows.append(case_runner(context, original, selected[case_key(original)], case_dir))
    for row in rows:
        row['target_status'] = target_status(row['result'])
    return rows


def attempt_folder(request, work_root, run_id):
    protected = [path for path in roots(request.get('native_request', {})) if path.is_dir()]
    if 'diagnostic_request' in request:
        from alignment.evidence import bound
        protected.extend(p for p in roots(bound(request['diagnostic_request'])) if p.is_dir())
    folder = output(work_root, run_id, protected) / 'tensor' / uuid4().hex
    folder.mkdir(parents=True)
    return folder


def run(request, work_root, run_id, action):
    from .npu_cpu.entry import check_issued
    quality, token, selected = check_issued(request) if 'diagnostic_request' in request else upstream(request)
    folder = attempt_folder(request, work_root, run_id)
    path = folder / 'tensor-stage-manifest.json'
    manifest = {'schema_version': '1.0', 'task_id': 'vllm-precision-align', 'run_id': run_id, 'operation': action,
                'manifest': str(path), 'started_at': now(), 'status': 'running', 'inputs': request}
    write(path, manifest)
    sources = capture_sources(request, folder, run_id)
    context = {'quality': quality, 'request': request, 'run_id': run_id, 'sources': sources}
    rows = prepare_cases(context, token, selected, folder)
    return finish(folder, request, manifest, rows, sources)


def capture_sources(request, folder, run_id):
    evidence = list(request['evidence'])
    if request.get('handoff') == 'npu_cpu':
        from .npu_cpu.reuse import previous_reports
        evidence.extend(previous_reports(folder.parent, run_id, request['quality_report'], request['token_report']))
    return Sources(evidence)


def finish(folder, request, manifest, rows, sources):
    path = folder / 'tensor-stage-manifest.json'
    result = aggregate(rows)
    verdict = {'comparison_result': result, 'alignment_status': result, 'target_status': target_status(result)}
    if request.get('handoff') == 'npu_cpu':
        from .npu_cpu.workflow import evidence_scope
        verdict.update(evidence_scope(rows, result))
    report = {key: manifest[key] for key in ('schema_version','task_id','operation','run_id')}
    report.update(quality_report=request['quality_report'], token_report=request['token_report'], cases=rows,
                  uncovered=sources.issues, **verdict)
    report_path = folder / 'tensor-report.json'
    write(report_path, report)
    manifest.update(status='completed', success=True, finished_at=now(), tensor_report=ref(report_path),
                    **verdict, plans=[row['plan'] for row in rows if row.get('plan')],
                    npu_bundles=[row['npu'] for row in rows if row.get('npu_capture_status') == 'complete'])
    if request.get('handoff') == 'npu_cpu':
        manifest['diagnostic_requests'] = [row['diagnostic_request'] for row in rows if row.get('diagnostic_request')]
    write(path, manifest)
    return 0, {k: manifest[k] for k in ('task_id','operation','run_id','status','manifest','alignment_status',
                                         'plans','npu_bundles','tensor_report','target_status','comparison_result','diagnostic_requests','evidence_kind')
               if k in manifest}
