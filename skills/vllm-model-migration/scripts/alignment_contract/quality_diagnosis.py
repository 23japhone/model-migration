"""质量报告中的诊断范围与逐题重放授权。"""


CONFIRMED_CHANGE = 'confirmed_sample_change'
REGRESSED_SAMPLE = 'regressed_sample'
FAILED_ROSTER = 'failed_subset_roster'


def scope_key(row):
    return row['subset'], row['metric'], row.get('direction')


def sample_key(row):
    return row['subset'], row['sample_id']


def selected_pairs(row, failed):
    for item in row.get('sample_comparison', {}).get('items', []):
        scope = {'subset':item['subset'], 'sample_id':item['sample_id']}
        if item.get('diagnostic'):
            yield {**scope, 'selection_basis':CONFIRMED_CHANGE, 'change':item['change']}
        elif failed and (item.get('precision_target') == 'fail' or
                         ('precision_target' not in item and item.get('change') in ('degraded', 'correct_to_wrong'))):
            yield {**scope, 'selection_basis':REGRESSED_SAMPLE}


def build_scopes(report):
    dataset = report['baseline']['dataset']
    for row in report['scores']:
        diagnosis = scope_for(row)
        if diagnosis:
            yield {'dataset':dataset, 'subset':row['subset'], 'metric':row['metric'],
                   'direction':row.get('direction'), **diagnosis}


def scope_for(row):
    failed = row['precision_target'] == 'fail' and row.get('comparability') == 'pass'
    cases = list(selected_pairs(row, failed))
    agreement = row.get('sample_agreement')
    roster = failed and not cases and agreement is None and row['subset'] is not None
    pending = pending_reason(agreement, failed and not cases and not roster)
    if cases or roster or pending:
        return {'cases':cases, 'allow_subset_roster':roster, 'pending_reason':pending}
    return None


def pending_reason(agreement, unlocated_failure):
    if agreement and (agreement['coverage'] != 'complete' or agreement.get('reason')):
        return agreement.get('reason') or '部分或全部逐题身份或评分无法核验'
    return '无法定位到题，未达标分项缺少可定界的原题' if unlocated_failure else None


def next_action(report):
    scopes = list(build_scopes(report))
    if not scopes:
        return None
    dataset = report['baseline']['dataset']
    failed = [{'dataset':dataset, 'subset':row['subset'], 'metric':row['metric']}
              for row in report['scores'] if row['precision_target'] == 'fail' and row.get('comparability') == 'pass']
    return {'stage':'精度比较', 'tasks':['Token 预测对齐','张量与算子对齐'], 'requires_separate_run':True,
            'failed_scores':failed, 'diagnostic_scopes':scopes}


def checked_scopes(report):
    """None 表示历史报告，空数组表示新版报告没有诊断范围。"""
    action = report.get('next_action') or {}
    if 'diagnostic_scopes' not in action and not any('sample_agreement' in row for row in report.get('scores', [])):
        return None
    if ((report.get('task_id'), report.get('operation'), report.get('status')) !=
            ('vllm-precision-compare', 'run', 'completed') or
            report['conclusions'].get('evaluation_validity') != 'pass'):
        raise ValueError('诊断范围需要已完成的有效任务质量报告')
    expected = next_action(report)
    if (expected is not None and any(action.get(key) != expected[key]
                                    for key in ('diagnostic_scopes', 'failed_scores', 'requires_separate_run'))
            or expected is None and action.get('diagnostic_scopes')):
        raise ValueError('诊断范围与质量报告的逐题证据不符')
    return action.get('diagnostic_scopes', [])


def scope_index(scopes):
    return {scope_key(row): (row['allow_subset_roster'], {sample_key(item):item for item in row['cases']})
            for row in scopes}


def checked_trigger(row, trigger, scopes):
    subset, identifier = sample_key(row)
    scope, metric, direction = scope_key(trigger)
    allowed = scopes.get((scope, metric, direction))
    if not allowed or scope not in (None, subset):
        raise ValueError('诊断题超出已绑定的质量分项')
    roster, cases = allowed
    if trigger['selection_basis'] == FAILED_ROSTER and roster and scope == subset:
        return
    expected = cases.get((subset, identifier))
    if not expected or any(trigger.get(key) != expected.get(key) for key in ('selection_basis', 'change')):
        raise ValueError('诊断题号或差异方向与首轮逐题证据不符')
