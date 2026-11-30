"""沿已核验的 Token 首异常和单题计划投影张量报告。"""
import json

from coordination.runtime import sources
from .evidence import (ERRORS, case_key, comparison, evidence_kind, fields, indexed, one_entry,
                       require, stage_report)


def checked_plan(row, upstream):
    plan = sources.bound(row['plan'])
    require((plan.get('format'), case_key(plan['case']), plan['position']) ==
            ('tensor-plan-v1', case_key(upstream), upstream['first_anomalous_token']), '采集计划题号或位置不符')
    require((plan['quality_report'], plan['comparison']) ==
            (upstream['quality_report'], upstream['comparison']), '采集计划绑定了其他质量报告或预测比较')
    return plan


def keyed(rows, field):
    index = {row[field]: row for row in rows}
    require(len(index) == len(rows), '张量计划或报告存在重复调用或槽位')
    return index


def rank_results(rows, ranks):
    groups, identities = {}, set()
    for row in rows:
        slot = row['slot']
        states, seen = groups.setdefault(slot, (set(), {'gpu':set(), 'npu':set()}))
        states.add(row['result'])
        if row['result'] not in ('pass','fail'):
            continue
        pair = row['ranks']
        key = (slot, json.dumps(row['partition'], sort_keys=True), pair['gpu'], pair['npu'])
        require(key not in identities, '重复的逻辑分片与 rank 配对')
        identities.add(key)
        for side in seen:
            require(type(pair[side]) is int and pair[side] in ranks, '比较记录含计划以外的 rank')
            seen[side].add(pair[side])
    results = {}
    for slot, (states, seen) in groups.items():
        complete = states == {'pass'} and all(found == ranks for found in seen.values())
        results[slot] = 'fail' if 'fail' in states else 'pass' if complete else 'not_evaluated'
    return results


def call_coverage(call, measured_slots, ranks):
    planned = keyed(call['slots'], 'id')
    if ranks:
        observed = rank_results(measured_slots, set(ranks))
    else:
        observed = {key:value['result'] for key, value in keyed(measured_slots, 'slot').items()}
    require(observed.keys() <= planned.keys(), '报告含计划以外的槽位')
    results = {name: observed.get(name) for name in planned}
    return {'call': call['id'], 'planned': len(planned),
            'assessed': sum(value in ('pass', 'fail') for value in results.values()),
            'failed': [slot for slot, value in results.items() if value == 'fail'],
            'unassessed': [slot for slot, value in results.items() if value not in ('fail', 'pass')]}


def checked_measurements(report, plan):
    result = report['result']
    require(result in {'aligned', 'mismatch', 'insufficient_evidence', 'not_evaluated'}, '未知双端张量结果')
    planned, observed = keyed(plan['calls'], 'id'), keyed(report['calls'], 'id')
    require(observed.keys() <= planned.keys(), '报告含计划以外的调用')
    calls = [call_coverage(call, observed.get(name, {}).get('slots', []), plan.get('ranks')) for name, call in planned.items()]
    if result == 'aligned':
        if plan.get('ranks'):
            require(report.get('capture_status') == 'complete', 'TP rank 原件覆盖不全')
        missing = [f"{c['call']}.{slot}" for c in calls for slot in c['unassessed']]
        require(not missing, '计划槽位缺少判定：' + '、'.join(missing))
        require(calls and all(c['planned'] and c['planned'] == c['assessed'] and not c['failed'] for c in calls),
                '缺少全部计划槽位的一致证据')
    if result == 'mismatch':
        require(any(c['failed'] for c in calls), '差异报告缺少超限调用与槽位')
    first = report.get('first_exceedance')
    if first is not None:
        require(any(c['call'] == first['call'] and first['slot'] in c['failed'] for c in calls), '首个超限槽位不符')
    return calls


def measured(row, upstream, policy, plan):
    report = comparison(row, 'tensor')
    require((case_key(report['case']), report['position'], report['plan'], report['tensor_alignment']) ==
            (case_key(upstream), upstream['first_anomalous_token'], row['plan'], policy), '张量题号、位置、计划或容差不符')
    require(row['reproduction']['status'] == 'reproduced', '缺少目标步复现证据')
    for side in ('gpu', 'npu'):
        require(report['evidence'][side] == row[side], '张量包引用不符')
    require(report['evidence']['plan'] == row['plan'], '张量比较来源计划不符')
    kind = evidence_kind(report['evidence_kind'])
    if upstream['evidence_kind'] == 'synthetic':
        kind = 'synthetic'
    elif upstream['evidence_kind'] != 'runtime' and kind == 'runtime':
        kind = 'unspecified'
    cpu = report.get('cpu_check')
    detail = {**fields(report, ('result', 'first_exceedance', 'capture_status', 'coverage', 'scope_uncovered',
                              'target_status', 'largest_error')), 'calls': checked_measurements(report, plan),
            'cpu_check': cpu if isinstance(cpu, dict) else {'common_reference': 'not_evaluated'},
            'comparison': row['comparison'], 'evidence_kind': kind, 'tolerance': policy}
    if report['result'] == 'not_evaluated' and not policy:
        detail['reason'] = '已有双端比较，本次未指定张量容差'
    return detail


def project_case(row, upstream, policy):
    require(row and row.get('source_result') == 'mismatch', '缺少与 Token 异常对应的第三遍记录')
    if row.get('diagnostic_request'):
        request = sources.bound(row['diagnostic_request'])
        require(request['format'] == 'npu-cpu-diagnostic-request-v1' and request['case'] ==
                fields(upstream, ('subset', 'sample_id')), 'NPU/CPU 诊断请求的题号不符')
        require(all(request[key] == upstream[key] for key in ('quality_report', 'token_report', 'comparison'))
                and request['position'] == upstream['first_anomalous_token'], '诊断请求未绑定本题首差')
        require(request['tensor_tolerances']['floating_overrides'] == policy, '诊断请求的有效容差覆盖不同')
        from .npu_cpu import project
        return project(row, request, upstream)
    detail = fields(row, ('plan', 'reproduction', 'scope_uncovered', 'gpu_capture_status', 'npu_capture_status', 'topology'))
    if 'position' in row:
        require(row['position'] == upstream['first_anomalous_token'], '张量记录的异常位置不符')
    plan = checked_plan(row, upstream) if row.get('plan') else None
    if plan and plan.get('topology'):
        detail['topology'] = plan['topology']
    if row.get('comparison'):
        require(plan, '张量比较缺少绑定计划')
        detail.update(measured(row, upstream, policy, plan))
    else:
        detail.update(result='insufficient_evidence', stage_result=row['result'],
                      reason=row.get('reason') or row.get('npu_measurement_issue') or '缺少有效的双端张量比较')
    return detail


def scope_cases(manifest, scope, eligible, layer, policy):
    entry = one_entry(manifest, 'tensor_alignment', scope['quality_report'])
    require(entry.get('token_report') == scope['token_report'], '第三遍记录属于另一份 Token 报告')
    report = stage_report(manifest, entry, 'tensor')
    require(report['token_report'] == scope['token_report'], '第三遍报告的 Token 来源不符')
    scope = {**scope, 'tensor_report': entry['tensor_report']}
    layer.reports.append({**scope, 'uncovered': report.get('uncovered', [])})
    rows = indexed(report['cases'], layer, scope)
    active = {key for key, row in rows.items() if row and row.get('result') != 'not_triggered'}
    if active.difference(case_key(row) for row in eligible):
        layer.gap(scope, '张量报告含已确认 Token 首异常范围以外的比较')
    for upstream in eligible:
        item = {**scope, **fields(upstream, ('subset', 'sample_id')), 'position': upstream['first_anomalous_token']}
        try:
            item.update(project_case(rows.get(case_key(upstream)), upstream, policy))
        except ERRORS as exc:
            item.update(result='insufficient_evidence', reason=str(exc))
        layer.cases.append(item)
