"""把已核验且明确失败的质量分项映射到稳定的原题标识。"""
from sys import float_info

from alignment_contract.quality_diagnosis import FAILED_ROSTER, sample_key

def case_key(item):
    if not isinstance(item, dict):
        raise ValueError('样本条目须为对象')
    subset = item.get('subset')
    identifier = item['sample_id']
    if not isinstance(subset, str) or not subset:
        raise ValueError('样本缺少具体子集')
    if type(identifier) not in (str, int) or identifier == '':
        raise ValueError('缺少有效稳定题号')
    return subset, identifier


def failing_rows(report):
    target = report.get('conclusions', {}).get('precision_target')
    if target not in ('pass', 'fail', 'not_evaluated'):
        raise ValueError('来源未给出任务质量结论')
    if target == 'not_evaluated' and report.get('quality_measurement_started') is False:
        return []
    if (report.get('task_id'), report.get('operation'), report.get('status')) != (
            'vllm-precision-compare', 'run', 'completed'):
        raise ValueError('质量来源不是已完成的任务质量报告')
    if target != 'fail':
        return []
    if report['conclusions'].get('evaluation_validity') != 'pass':
        raise ValueError('首轮测量无效')
    return checked_failed_rows(report)


def checked_failed_rows(report):
    rows = [row for row in report['scores'] if row.get('precision_target') == 'fail'
            and row.get('comparability') == 'pass']
    dataset = report['baseline']['dataset']
    declared = report['next_action']
    expected = {(dataset, row['subset'], row['metric']) for row in rows}
    actual = {(row['dataset'], row['subset'], row['metric']) for row in declared['failed_scores']}
    if not rows or actual != expected or declared.get('requires_separate_run') is not True:
        raise ValueError('质量交接与未达标项不符')
    if any(row.get('direction') not in ('higher', 'lower') for row in rows):
        raise ValueError('质量失败项的指标方向未知')
    return rows


def degraded(gpu, npu, direction):
    if any(type(value) not in (bool, int, float) or not -float_info.max <= value <= float_info.max for value in (gpu, npu)):
        raise ValueError('逐题评分须为有限数值')
    return npu < gpu if direction == 'higher' else npu > gpu


def reported_pairs(row):
    samples = row.get('sample_comparison') or {}
    if samples.get('status') not in ('completed', 'partial'):
        return {}
    result = {}
    for item in samples['items']:
        key = case_key(item)
        if key in result or row['subset'] not in (None, key[0]):
            raise ValueError('首轮逐题记录重复或与分项不匹配')
        result[key] = item
    return result


def cases_for_score(native, row):
    pairs = reported_pairs(row)
    cases = [key for key, item in pairs.items() if (
        item['precision_target'] == 'fail' if 'precision_target' in item
        else degraded(item['gpu_score'], item['npu_score'], row['direction']))]
    if native.ordinary:
        rosters = {name: set(native.roster(name)) for name, _ in cases}
        if any(identifier not in rosters[name] for name, identifier in cases):
            raise ValueError('退化题不在首轮普通评测的冻结名册内')
    if not cases and row['subset'] is not None:
        return [(row['subset'], identifier) for identifier in native.roster(row['subset'])], 'failed_subset_roster'
    return cases, 'regressed_sample'


def select_rows(rows, native, quality_ref, dataset):
    indexed = {}
    pending = []
    coverage = []
    for row in rows:
        scope = {'metric': row['metric'], 'subset': row['subset']}
        try:
            cases, source = cases_for_score(native, row)
        except (OSError, ValueError, KeyError, TypeError) as error:
            pending.append({**scope, 'reason': str(error)})
            continue
        if not cases:
            pending.append({**scope, 'reason': '无法定位到题，缺少退化题或失败子集的完整名册'})
        coverage.append({**scope, 'selection_basis': source, 'selected_count': len(cases)})
        for key in cases:
            case = indexed.setdefault(key, {'subset': key[0], 'sample_id': key[1], 'triggers': []})
            case['triggers'].append({**scope, 'direction': row['direction'], 'selection_basis': source})
    return {'format': 'token-case-selection-v1', 'quality_report': quality_ref, 'dataset': dataset,
            'cases': list(indexed.values()), 'scope_coverage': coverage, 'pending_scopes': pending, 'uncovered': native.issues}


def candidates(scope, native):
    if scope['allow_subset_roster']:
        subset = scope['subset']
        try:
            roster = native.roster(subset)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return [], [str(error)]
        return [{'subset':subset, 'sample_id':identifier, 'selection_basis':FAILED_ROSTER}
                for identifier in roster], []
    rows = scope['cases']
    rosters, gaps = {}, []
    for subset in dict.fromkeys(row['subset'] for row in rows):
        try:
            rosters[subset] = set(native.roster(subset))
        except (OSError, ValueError, KeyError, TypeError) as error:
            gaps.append(f'{subset}：{error}')
    return [row for row in rows if row['sample_id'] in rosters.get(row['subset'], ())], gaps


def scope_coverage(scope, rows):
    counts = {}
    for row in rows:
        basis = row['selection_basis']
        counts[basis] = counts.get(basis, 0) + 1
    return [{**scope, 'selection_basis':basis, 'selected_count':count} for basis, count in counts.items()]


def select_scopes(scopes, native, quality_ref, dataset):
    indexed, coverage, pending = {}, [], []
    for declared in scopes:
        scope = {key:declared[key] for key in ('metric', 'subset')}
        reason = declared['pending_reason']
        rows, gaps = candidates(declared, native)
        if len(rows) < len(declared['cases']) or (declared['allow_subset_roster'] and not rows):
            reason = reason or '部分或全部诊断题缺少首轮冻结名册'
        if reason or gaps:
            pending.append({**scope, 'reason':'；'.join([*([reason] if reason else []), *gaps])})
        for case in rows:
            key = sample_key(case)
            item = indexed.setdefault(key, {'subset':key[0], 'sample_id':key[1], 'triggers':[]})
            details = {k:case[k] for k in ('selection_basis', 'change') if k in case}
            item['triggers'].append({**scope, **details, 'direction':declared['direction']})
        coverage.extend(scope_coverage(scope, rows))
    return {'format':'token-case-selection-v1', 'quality_report':quality_ref, 'dataset':dataset,
            'cases':list(indexed.values()), 'scope_coverage':coverage, 'pending_scopes':pending, 'uncovered':native.issues}
