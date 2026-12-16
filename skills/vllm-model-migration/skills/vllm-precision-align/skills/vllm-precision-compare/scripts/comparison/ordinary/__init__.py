"""比较客户 GPU 声明与本次普通评测，逐项保存范围、样本交集和缺项。"""
from functools import partial

from alignment_contract.sample_agreement import report_target, verdict as combine, with_required_samples
from alignment_contract.quality_diagnosis import next_action
from ..quality import target
from ..sample_identity import map_samples
from ..sample_targets import assess, missing_samples
from ..samples import compare_samples, numeric
from .aggregation import aggregate, can_aggregate, gpu_scope_score, grouped_details, native_value, reduction
from ..units import declaration, gpu_sample, normalized_part


def verdict(items):
    return combine(row['precision_target'] for row in items)


def sample_outcome(row, declared, samples, spec, parts):
    pairs = samples['items']
    if not pairs:
        row.update(comparability='review_required', precision_target='not_evaluated')
        return
    if can_aggregate(parts, spec):
        row['gpu_score'] = aggregate([numeric(r['gpu_score']) for r in pairs], spec)
        row['npu_score'] = aggregate([numeric(r['npu_score']) for r in pairs], spec)
        row['score_source'] = 'matched_sample_' + reduction(spec)
        target(row, declared, None, spec, 'customer_provided')
        return
    for item in pairs:
        item['direction'] = row['direction']
        item['npu_score'] = numeric(item['npu_score'])
        target(item, declared, None, spec, 'customer_provided')
    row.update(score_source='individual_samples', comparability='pass', precision_target=verdict(pairs),
               gpu_score=None, npu_score=None)


def choose_parts(declared, measured, gpu_scope):
    name, subset = declared['metric'], declared.get('subset')
    parts = [r for r in measured['scores'] if r['metric'] == name and subset in (None, r['subset'])]
    if not parts:
        raise ValueError('本次有效普通评测缺少该子集或指标')
    if subset is None and gpu_scope and set(gpu_scope) <= {r['subset'] for r in parts}:
        parts = [r for r in parts if r['subset'] in gpu_scope]
    return parts


def matching_sample_parts(parts, declared, gpu_scope):
    requested = {(s.get('subset', declared.get('subset')), s['sample_id']) for s in declared['sample_results']}
    eligible = [r for r in parts if not gpu_scope or r['subset'] in gpu_scope]
    matched = []
    for part in eligible:
        subset = part['subset']
        if any((subset, s['sample_id']) in requested or (None, s['sample_id']) in requested for s in part['samples']):
            matched.append(part)
    return matched or eligible


def parts_for(declared, measured, gpu_scope, *, samples_only=False):
    name = declared['metric']
    parts = choose_parts(declared, measured, gpu_scope)
    protocol = measured['protocol']['metrics'][name]
    # 同一分项的两项依据共用阈值单位。混合百分数、比例回执时统一使用比例。
    raw_units = {part.get('unit', protocol['unit']) for part in parts} & {'ratio', 'percent'}
    if samples_only:
        parts = matching_sample_parts(parts, declared, gpu_scope)
        if not parts:
            raise ValueError('客户和普通 NPU 结果没有相同稳定样本 ID 的有效逐题成绩')
    parts = [normalized_part(part, protocol) for part in parts]
    first = parts[0]
    identity = ('unit', 'direction', 'aggregation', 'selector', 'sample_kind')
    if any(any(r.get(k) != first.get(k) for k in identity) for r in parts[1:]):
        raise ValueError('各子集的原生指标定义、方向、单位或聚合不同')
    if len({r['subset'] for r in parts}) != len(parts):
        raise ValueError('同一原生子集指标不唯一')
    # 同名分项可能有不同定义；采用当前子集实际记录的 selector。
    spec = {**protocol, 'threshold_unit': 'percent' if raw_units == {'percent'} else first['unit'],
            'bounded_ratio': first.get('bounded_ratio', False),
            **{k:first[k] for k in identity if k in first}}
    return parts, spec


def attach_samples(row, declared, parts, spec, gpu_scope, unresolved):
    samples = [s for part in parts for s in part['samples'] if gpu_scope is None or s['subset'] in gpu_scope]
    pairs = compare_samples(declared, {'sample_kind': spec['sample_kind'], 'samples': samples},
                            gpu_value=partial(gpu_sample, spec=spec), unresolved=unresolved)
    row['sample_comparison'] = pairs
    if pairs['unmatched_count']:
        row['reasons'].append(f"客户逐题成绩有 {pairs['unmatched_count']} 条缺少唯一可比的原题")
    return pairs


def compare_basis(basis, row, item, measured, gpu_scope, groups, unresolved=()):
    common = basis == 'common_samples'
    parts, spec = parts_for(item, measured, gpu_scope, samples_only=common)
    declared = declaration(item, spec, groups)
    result = {'basis': basis, 'unit': spec['unit'], 'direction': spec['direction'],
              'aggregation': spec['selector']['aggregation'], 'gpu_subsets': gpu_scope,
              'npu_subsets': [part['subset'] for part in parts]}
    if common:
        pairs = attach_samples(row, declared, parts, spec, gpu_scope, unresolved)
        matched_subsets = sorted({p['subset'] for p in pairs['items']})
        result.update(gpu_sample_count=pairs['matched'], npu_sample_count=pairs['matched'],
                      gpu_subsets=matched_subsets, npu_subsets=matched_subsets)
        result['sample_agreement'] = assess(row, declared, pairs, spec)
        try:
            sample_outcome(result, declared, pairs, spec, parts)
        except (ValueError, KeyError, TypeError) as error:
            row['reasons'].append(str(error))
            result.update(comparability='review_required', precision_target='not_evaluated')
        result['aggregate_precision_target'] = result['precision_target']
        result['precision_target'] = with_required_samples(result['precision_target'], result['sample_agreement'])
        return result

    counts = [p.get('count') for p in parts]
    if all(type(n) == int for n in counts):
        result['npu_sample_count'] = sum(counts)
    if 'gpu_score' not in item and not any(
            p.get('native_total') is not None or p.get('value') is not None for p in parts):
        raise ValueError('两端仅有逐题成绩，按共同题号比较')
    result['npu_score'], result['score_source'] = native_value(parts, spec, item.get('subset'))
    result.update(gpu_scope_score(item, spec, gpu_scope, groups))
    target(result, declared, None, spec, 'customer_provided')
    return result


def common_basis(row, baseline, item, measured, gpu_scope, groups):
    try:
        mapped, unresolved = map_samples(baseline, item, measured, gpu_scope)
        result = compare_basis('common_samples', row, mapped, measured, gpu_scope, groups, unresolved)
    except (ValueError, KeyError, TypeError) as error:
        reason = str(error)
        row['reasons'].append(reason)
        pairs = missing_samples(item, reason)
        row['sample_comparison'] = pairs
        result = {'basis':'common_samples', 'comparability':'review_required', 'precision_target':'not_evaluated',
                  'reasons':[reason], 'sample_agreement':assess(row, item, pairs, {})}
        result['sample_agreement']['reason'] = reason
        result['sample_agreement']['precision_target'] = 'not_evaluated'
    row['sample_agreement'] = result['sample_agreement']
    return result


def project_basis(row):
    comparisons = row['comparisons']
    outcome = with_required_samples(verdict(comparisons), row.get('sample_agreement'))
    # 保留决定结论的实际分数。独立的覆盖缺口由 sample_agreement 解释。
    if comparisons:
        deciding = next((basis for basis in comparisons if basis['precision_target'] == outcome), comparisons[0])
        row.update(deciding)
    row['precision_target'] = outcome


def score(baseline, item, measured, groups=()):
    subset = item.get('subset')
    row = {'subset': subset, 'metric': item['metric'], 'comparability': 'review_required',
           'precision_target': 'not_evaluated', 'reasons': [], 'comparisons': [],
           'gpu_score': item.get('gpu_score'), 'npu_score': None}
    if measured['protocol']['dataset'] != baseline['dataset']:
        row['reasons'].append('NPU 测量没有对应的数据集')
        return row
    gpu_scope = [subset] if subset else baseline.get('subset_list')
    if groups:
        gpu_scope = [g['subset'] for g in groups]
    try:
        row['comparisons'].append(compare_basis('reported_scope', row, item, measured, gpu_scope, groups))
    except (ValueError, KeyError, TypeError) as error:
        row['reasons'].append(str(error))
    if item.get('sample_results'):
        row['comparisons'].append(common_basis(row, baseline, item, measured, gpu_scope, groups))
    project_basis(row)
    return row


def range_gaps(rows):
    for row in rows:
        if row.get('subset') is not None:
            continue
        scope = next((item for item in row['comparisons'] if item['basis'] == 'reported_scope'), None)
        if scope is None:
            continue
        gpu, npu = scope['gpu_subsets'], scope['npu_subsets']
        if gpu is None:
            yield f"{row['metric']} 总分的 GPU 子集范围未填报，NPU 范围为 {npu}"
        elif set(gpu) != set(npu):
            yield f"{row['metric']} 总分范围不同，GPU 为 {gpu}，NPU 为 {npu}"


def scope_gaps(measured, rows):
    specific = {(r['subset'], r['metric']) for r in rows if r['subset'] is not None}
    gaps = [f"{r['subset']}/{r['metric']} 仅有 NPU 子集分" for r in measured['scores']
            if (r['subset'], r['metric']) not in specific]
    compared = [(r['subset'], r['selector']) for r in measured['scores'] if 'selector' in r]
    for subset, available in measured.get('available_metrics', {}).items():
        for selector in available:
            if (subset, selector) not in compared:
                gaps.append(f"{subset}/{selector['name']} 为本次普通评测额外指标")
    gaps.extend(range_gaps(rows))
    return gaps


def compare(req, measured, refs, issues):
    baseline = req['baseline']
    rows = [score(baseline, row, measured) for row in baseline['scores']]
    rows.extend(score(baseline, item, measured, groups)
                for item, groups in grouped_details(baseline, measured))
    outcome = report_target(rows)
    uncovered = list(dict.fromkeys([*issues, *measured.get('uncovered', []), *scope_gaps(measured, rows)]))
    for row in rows:
        uncovered.extend(f"{row['subset'] or '总分'}/{row['metric']}：{s}" for s in row['reasons'])
    report = {'schema_version':'1.0', 'task_id':'vllm-precision-compare', 'operation':'run', 'status':'completed',
              'baseline':baseline, 'scores':rows, 'source':'reused', 'comparison_basis':'customer_provided',
              'formal_requests':0, 'evidence':refs, 'uncovered':uncovered, 'conclusions':{'evaluation_validity':'pass',
              'comparability':'pass' if outcome in ('pass', 'fail') else 'review_required', 'precision_target':outcome}}
    report.update({key: measured[key] for key in ('graph_execution', 'continuous_batching') if key in measured})
    if action := next_action(report):
        report['next_action'] = action
    return report
