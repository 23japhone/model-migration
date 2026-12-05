"""比较客户 GPU 声明与本次普通评测，逐项保存范围、样本交集和缺项。"""
from functools import partial

from ..quality import target
from ..samples import compare_samples, numeric
from .aggregation import aggregate, can_aggregate, gpu_scope_score, grouped_details, native_value, reduction
from .units import declaration, gpu_sample, normalized_part


def verdict(items):
    states = {row['precision_target'] for row in items}
    if 'fail' in states:
        return 'fail'
    return 'pass' if 'pass' in states else 'not_evaluated'


def sample_outcome(row, declared, samples, spec, parts):
    pairs = samples['items']
    if not pairs:
        raise ValueError('客户和普通 NPU 结果没有相同稳定样本 ID 的有效逐题成绩')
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


def attach_samples(row, declared, parts, spec, gpu_scope):
    samples = [s for part in parts for s in part['samples'] if gpu_scope is None or s['subset'] in gpu_scope]
    pairs = compare_samples(declared, {'sample_kind': spec['sample_kind'], 'samples': samples},
                            gpu_value=partial(gpu_sample, spec=spec))
    row['sample_comparison'] = pairs
    if pairs['unmatched_count']:
        row['reasons'].append(f"客户逐题成绩有 {pairs['unmatched_count']} 条缺少唯一可比的原题")
    used = {(r['subset'], r['sample_id']) for r in pairs['items']}
    pairs['npu_only'] = [{'subset':s['subset'], 'sample_id':s['sample_id']} for s in samples
                         if (s['subset'],s['sample_id']) not in used]
    return pairs


def compare_basis(basis, row, item, measured, gpu_scope, groups):
    common = basis == 'common_samples'
    parts, spec = parts_for(item, measured, gpu_scope, samples_only=common)
    declared = declaration(item, spec, groups)
    result = {'basis': basis, 'unit': spec['unit'], 'direction': spec['direction'],
              'aggregation': spec['selector']['aggregation'], 'gpu_subsets': gpu_scope,
              'npu_subsets': [part['subset'] for part in parts]}
    if common:
        pairs = attach_samples(row, declared, parts, spec, gpu_scope)
        matched_subsets = sorted({p['subset'] for p in pairs['items']})
        result.update(gpu_sample_count=pairs['matched'], npu_sample_count=pairs['matched'],
                      gpu_subsets=matched_subsets, npu_subsets=matched_subsets)
        sample_outcome(result, declared, pairs, spec, parts)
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
    bases = ['reported_scope', 'common_samples'] if item.get('sample_results') else ['reported_scope']
    for basis in bases:
        try:
            result = compare_basis(basis, row, item, measured, gpu_scope, groups)
            row['comparisons'].append(result)
        except (ValueError, KeyError, TypeError) as error:
            row['reasons'].append(str(error))
    outcome = verdict(row['comparisons'])
    # 原有平铺字段对应决定最终结论的依据，同时保留两份独立成绩。
    for comparison in row['comparisons']:
        if comparison['precision_target'] == outcome:
            row.update(comparison)
            break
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
    outcome = verdict(rows)
    uncovered = list(dict.fromkeys([*issues, *measured.get('uncovered', []), *scope_gaps(measured, rows)]))
    for row in rows:
        uncovered.extend(f"{row['subset'] or '总分'}/{row['metric']}：{s}" for s in row['reasons'])
    report = {'schema_version':'1.0', 'task_id':'vllm-precision-compare', 'operation':'run', 'status':'completed',
              'baseline':baseline, 'scores':rows, 'source':'reused', 'comparison_basis':'customer_provided',
              'formal_requests':0, 'evidence':refs, 'uncovered':uncovered, 'conclusions':{'evaluation_validity':'pass',
              'comparability':'pass' if outcome != 'not_evaluated' else 'review_required', 'precision_target':outcome}}
    if 'graph_execution' in measured:
        report['graph_execution'] = measured['graph_execution']
    if outcome == 'fail':
        report['next_action'] = {'stage':'精度比较', 'tasks':['Token 预测对齐','张量与算子对齐'],
                'requires_separate_run':True, 'failed_scores':[{'dataset':baseline['dataset'], 'subset':r['subset'],
                'metric':r['metric']} for r in rows if r['precision_target'] == 'fail']}
    return report
