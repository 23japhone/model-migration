"""客户回执只投影当前诊断及其已核验的 L0、L1 比较。"""
from coordination.runtime import sources
from .evidence import ERRORS, fields, require


def coverage_gap(row):
    if row.get('uncovered_apis') or row.get('warnings') or row.get('scope_uncovered'):
        return '模块或 API 对照仍有覆盖缺口或前向警告'
    if any(part.get('localization') == 'unresolved_after_api_checks' for part in row.get('l1', [])):
        return '模块已确认超限，本次可对照的 API 均通过，差异仍待定位'
    return None


def load_report(source, action, **expected):
    report = sources.bound(source)
    require((report['task_id'], report['operation'], report['status']) ==
            ('vllm-precision-compare', action, 'completed'), '缺少已完成的 CPU 对照报告')
    require(all(report[k] == v for k, v in expected.items()), 'CPU 对照绑定了其他调用或来源')
    require(sources.bound(report['evidence']['request']) == expected, 'CPU 对照请求与采集来源不同')
    sources.bound(expected['capture'])
    return report


def check_api_report(row, part):
    diagnostic, modules = row['diagnostic_request'], row['module_report']
    if part.get('reused_api_report'):
        previous = sources.bound(part['api_report'])
        old = sources.bound(previous['module_report'])
        require(part['target'] in old['failed_modules'] and old['diagnostic_request'] == previous['diagnostic_request'],
                '已复用 API 对照的原 L0 范围不符')
        before, after = sources.bound(previous['diagnostic_request']), sources.bound(diagnostic)
        before.pop('tensor_tolerances')
        after.pop('tensor_tolerances')
        require(before == after, '已复用 API 对照属于其他现场')
        diagnostic, modules = previous['diagnostic_request'], previous['module_report']
    return load_report(part['api_report'], 'api-cpu', diagnostic_request=diagnostic,
                       capture=part['capture'], module_report=modules)


def api_results(row, modules):
    findings = {k: [] for k in ('failed_apis', 'uncovered_apis', 'warnings', 'scope_uncovered')}
    for part in row['l1']:
        try:
            require(part['target'] in modules, 'L1 调用不在 L0 超限范围')
            if not part.get('api_report'):
                raise ValueError(part.get('reason') or 'L1 尚未采集')
            api = check_api_report(row, part)
            require(sources.bound(part['capture'])['targets'] == [part['target']], 'L1 采集目标与模块不同')
            for key in ('failed_apis', 'uncovered_apis', 'warnings'):
                findings[key].extend(api[key])
            findings['scope_uncovered'].extend(api['uncovered'])
        except ERRORS as exc:
            findings['scope_uncovered'].append({'target': part.get('target'), 'reason': str(exc)})
    for module in modules:
        if not any(part.get('target') == module for part in row['l1']):
            findings['scope_uncovered'].append({'target': module, 'reason': '缺少 L1 记录'})
    return findings


def project(row, request):
    detail = {**fields(row, ('result', 'target_status', 'reason', 'diagnostic_request', 'reproduction', 'cpu_status', 'capture_receipt', 'capture')),
              'tolerance': request['tensor_tolerances']}
    if not row.get('module_report'):
        require(row['result'] in ('awaiting_collection', 'not_reproduced', 'insufficient_evidence'),
                '模块差异或通过缺少 L0 报告')
        return detail
    l0 = load_report(row['module_report'], 'module-cpu', diagnostic_request=row['diagnostic_request'], capture=row['capture'])
    require(l0['result'] == row['result'] and l0['failed_modules'] == row['failed_modules'], '模块结果与逐题回执不同')
    if row.get('cpu_status') == 'completed' or 'execution' in l0:
        from migration_contracts.l0_execution import verify
        detail['execution'] = verify(l0, sources.bound, row['capture_receipt'])
    captured = sources.bound(row['capture'])
    require(captured['case'] == request['case'] and captured['position'] == request['position'], 'L0 采集题目或位置不符')
    findings = api_results(row, l0['failed_modules'])
    findings['scope_uncovered'].extend(l0['uncovered'])
    return {**detail, **findings, 'failed_modules': l0['failed_modules'], 'module_report': row['module_report'],
            'l1': row['l1'], 'capture': row['capture']}
