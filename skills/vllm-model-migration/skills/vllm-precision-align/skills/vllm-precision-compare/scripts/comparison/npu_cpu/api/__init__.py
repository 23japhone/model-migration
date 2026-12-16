"""只重放当前失败模块调用内、具有真实 NPU 输入的 L1 API。"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from ...evidence import bound
from . import inputs, native_csv, runtime
from ..binding import check_capture
from ..l0 import SCOPE, TARGET, record

ERRORS = (KeyError, ValueError, TypeError, OSError, RuntimeError, IndexError, subprocess.SubprocessError)


def key(row):
    return tuple(row[k] for k in TARGET)


def require_targets(capture, module):
    selected = [key(t) for t in capture['targets']]
    failed = {key(t) for t in module['failed_modules']}
    recorded = {key(t) for t in module['modules'] if t.get('result') == 'fail'}
    if not selected or len({t[:-1] for t in selected}) != len(selected) or not set(selected) <= failed & recorded:
        raise ValueError('L1 目标没有对应到当前 L0 报告的唯一失败模块调用')
    return selected


def validate_levels(diagnostic, capture, module, l0):
    if any(capture[k] != diagnostic[k] or module[k] != diagnostic[k] for k in SCOPE):
        raise ValueError('L1 现场与 L0 模块报告、冻结样本不同')
    topology = capture['topology']
    if topology != module['topology'] or topology != l0['topology']:
        raise ValueError('L1 的实际 rank/物理卡拓扑与 L0 不同')
    if diagnostic['npu_replay'].get('topology') not in (None, topology):
        raise ValueError('L1 拓扑与冻结部署不同')


def sources(request):
    if set(request) != {'diagnostic_request', 'capture', 'module_report'}:
        raise ValueError('L1 请求需要冻结诊断、L1 采集和 L0 模块报告')
    diagnostic_ref = request['diagnostic_request']
    capture, module = (bound(request[name]).value for name in ('capture', 'module_report'))
    diagnostic = check_capture(diagnostic_ref, capture, 'L1')
    if (module.get('format'), module.get('diagnostic_request')) != ('npu-cpu-module-report-v1', diagnostic_ref):
        raise ValueError('L0 模块报告与当前诊断请求不同')
    if bound(module['evidence']['request']).value != {'capture': module['capture'], 'diagnostic_request': diagnostic_ref}:
        raise ValueError('L0 模块报告没有绑定本次模块比较输入')
    l0 = bound(module['capture']).value
    check_capture(diagnostic_ref, l0, 'L0')
    validate_levels(diagnostic, capture, module, l0)
    if capture.get('w8a8_mode'):
        from .w8a8 import validate_peers
        validate_peers(capture,module,l0)
    if 'graph_trace' in capture or 'original_graph_trace' in diagnostic['npu_replay']:
        from ..l0 import check_reproduction
        check_reproduction(capture,diagnostic)
    return diagnostic, capture, require_targets(capture, module)


def api_kind(name):
    if name.startswith('Distributed.'):
        return 'distributed_api'
    if name.startswith('NPU.'):
        return 'npu_fused_api' if '.npu_fusion_attention.' in name else 'npu_api'
    return 'framework_api'


def blocked(names, status, reason):
    return {name: {'status': status, 'reason': reason} for name in names}


def replay(row, capture, get_context, folder):
    dump, files, missing = inputs.load(row)
    selected = dump['data']
    answers = {name: {'status': 'missing_evidence', 'reason': why} for name, why in missing.items()}
    native = {}
    if selected:
        try:
            context = get_context()
            native = runtime.execute(context, row, selected, files, folder)
            expected = {name: len(entry['output']) for name, entry in selected.items()}
            answers.update(native_csv.evaluate(native['summary'], native['details'], expected))
        except ERRORS as error:
            answers.update(blocked(selected, 'runtime_error' if isinstance(error, (RuntimeError, subprocess.SubprocessError)) else 'missing_evidence',
                                   str(error)))
    return [{'api': name, 'kind': api_kind(name), **answers[name]} for name in row['api_names']], native


def compare_observed(row,capture,get_context,folder,thresholds):
    if 'graph_trace' not in capture and row.get('state_backend') != 'eager':
        return replay(row,capture,get_context,folder)
    from ..aclgraph.api import evaluate
    observed = evaluate(row,thresholds)
    native = {'basis':'isolated_acc_check','status':'unavailable','reason':row.get('isolated_unavailable',
              '该后端边界无可映射的独立 msProbe API')}
    if row.get('api_names'):
        try:
            apis,csv = replay(row,capture,get_context,folder)
            native = {'basis':'isolated_acc_check','status':'completed' if csv else 'incomplete','apis':apis,'csv':csv}
        except ERRORS as exc:
            native['reason'] = str(exc)
    return observed,native


def collect_modules(capture, selected, get_context, work, gaps, thresholds=None, diagnostic=None):
    indexed = defaultdict(list)
    for row in capture['modules']:
        try:
            meta = record(row, capture['topology']['tp_size'])
            indexed[key(meta)[:-1]].append((meta, row))
        except ERRORS as error:
            gaps.append({'reason': str(error)})
    reports = []
    for index, target in enumerate(selected):
        identity = dict(zip(TARGET, target))
        matches = indexed.get(target[:-1], [])
        if len(matches) != 1 or key(matches[0][0]) != target:
            gaps.append({**identity, 'reason': 'L1 未取得唯一对应的异常模块调用及输入摘要'})
            continue
        meta, row = matches[0]
        try:
            folder = work / str(index)
            folder.mkdir()
            reports.append(module_result(row, capture, diagnostic, get_context, folder, thresholds, meta))
        except ERRORS as error:
            gaps.append({**identity, 'reason': str(error)})
    return reports


def module_result(row, capture, diagnostic, get_context, folder, thresholds, meta):
    if 'w8a8' in row:
        from .w8a8 import compare
        apis, native, execution = compare(row, capture, diagnostic, get_context, folder, replay)
        return {**meta, 'apis':apis, 'native':native, 'observed_execution':execution}
    apis, native = compare_observed(row, capture, get_context, folder, thresholds)
    return {**meta, 'apis':apis, 'native':native}


def statuses(row):
    yield row
    if row['status'] == 'missing_evidence':
        return  # 前向汇总与明细矛盾时，各输出不能独立升级为已确认结论。
    indices = defaultdict(list)
    for out in row.get('outputs', []):
        if out['status'] not in ('pass', row['status']):
            indices[out['status']].append(out['index'])
    for status, matched in indices.items():
        yield {**row, 'status': status, 'output_indices': matched}
    if row['status'] in ('numeric_error', 'warning') and row.get('missing_outputs'):
        yield {**row, 'status': 'missing_evidence', 'reason': '部分前向输出缺少明细'}


def summarize(modules, gaps):
    failed, unsupported, warnings = [], [], []
    collections = {'numeric_error': failed, 'warning': warnings, 'unsupported_cpu': unsupported,
                   'unsupported_api': unsupported}
    for module in modules:
        identity = {k: module[k] for k in TARGET}
        for api in module['apis']:
            for row in statuses({**identity, **api}):
                if row['status'] != 'pass':
                    collections.get(row['status'], gaps).append(row)
    return failed, unsupported, warnings


def run(request, request_ref, folder):
    diagnostic, capture, selected = sources(request)
    work = Path(tempfile.mkdtemp(prefix='acc-check-', dir=folder))
    gaps = list(capture['uncovered'])

    @lru_cache(maxsize=1)
    def preparation():
        try:
            return runtime.prepare(diagnostic, capture, work), None
        except ERRORS as error:
            return None, str(error)

    def context():
        value, error = preparation()
        if error is not None:
            raise ValueError(error)
        return value

    thresholds = None
    if 'graph_trace' in capture:
        from ..l0_slots import frozen_policy
        spec = diagnostic['tensor_tolerances']
        thresholds = frozen_policy(spec,bound(spec['source']).value)
    modules = collect_modules(capture, selected, context, work, gaps, thresholds, diagnostic)
    failed, unsupported, warnings = summarize(modules, gaps)
    incomplete = gaps or unsupported or warnings or not modules
    result = 'mismatch' if failed else 'insufficient_evidence' if incomplete else 'aligned'
    return {'format': 'npu-cpu-api-report-v1', **request, 'evidence': {'request': request_ref},
            **{k: capture[k] for k in SCOPE}, 'topology': capture['topology'],
            'modules': modules, 'failed_apis': failed, 'uncovered_apis': unsupported, 'warnings': warnings,
            'uncovered': gaps, 'result': result, 'target_status': {'mismatch': 'fail', 'aligned': 'pass',
                                                                  'insufficient_evidence': 'not_evaluated'}[result]}
