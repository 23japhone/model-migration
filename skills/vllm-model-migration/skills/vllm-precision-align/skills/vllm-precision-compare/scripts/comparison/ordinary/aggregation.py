"""用原指标聚合双方各自范围或共同题目的分数。"""
from collections import defaultdict
from decimal import Decimal
from statistics import median

from ..samples import numeric, sample_index, sample_score
from ..units import gpu_sample, gpu_value


def reduction(spec):
    selector = spec['selector']
    return None if selector.get('dimensions') else selector['aggregation']


REDUCERS = {'min': min, 'max': max, 'median': median, 'sum': sum}


def can_aggregate(parts, spec):
    if len({part.get('aggregation_identity') for part in parts}) != 1:
        return False
    rule = reduction(spec)
    if rule == 'mean':
        # 只有完整明细与已知原生均值矛盾时，改用逐题判定。
        return all(p.get('sample_mean_verified', True) or p.get('value') is None
                   or len(p['samples']) != p.get('count') for p in parts)
    return rule in REDUCERS


def aggregate(values, spec):
    if not values:
        raise ValueError('该范围没有逐题成绩')
    rule = reduction(spec)
    if rule == 'mean':
        return sum(values) / len(values)
    if rule not in REDUCERS:
        raise ValueError('缺少该原生聚合所需的统计量')
    return REDUCERS[rule](values)


def gpu_detail(item, spec, scope):
    entries = sample_index(item['sample_results'], item.get('subset'))
    by_id = {}
    values = []
    subsets = set()
    for (subset, identifier), rows in entries.items():
        if subset is not None and scope is not None and subset not in scope:
            raise ValueError('逐题成绩超出客户声明的子集范围')
        others = by_id.setdefault(identifier, set())
        if len(rows) != 1 or (others and (subset is None or None in others)):
            raise ValueError('GPU 明细含重复或子集不明确的题号，无法还原汇总分')
        others.add(subset)
        subsets.add(subset)
        value = gpu_sample(rows[0]['score'], spec)
        values.append(Decimal(sample_score(value, spec['sample_kind'])))
    known = sorted(subsets) if None not in subsets else scope
    return aggregate(values, spec), len(values), known


def complete_samples(part):
    rows = part.get('samples', [])
    if not rows or len(rows) != part.get('count'):
        raise ValueError('缺少该范围的完整逐题成绩或聚合分母')
    if len({(s['subset'], s['sample_id']) for s in rows}) != len(rows):
        raise ValueError('NPU 明细含重复题号')
    return [numeric(r['score']) for r in rows]


def weighted_sum(part):
    if part.get('native_sum') is not None:
        return numeric(Decimal(part['native_sum']))
    value = part.get('value')
    if value is None:
        value = part.get('native_total')
    if value is None:
        return sum(complete_samples(part))
    mean = numeric(value)
    count = part['count']
    rows = part.get('samples', [])
    if len(rows) == count:
        total = sum(numeric(row['score']) for row in rows)
        if float(total / count) == float(mean):
            return total
    return mean * count


def native_value(parts, spec, subset):
    if len(parts) == 1:
        part = parts[0]
        key = 'native_total' if subset is None and 'native_total' in part else 'value'
        if part.get(key) is not None:
            return numeric(part[key]), 'native_report'
    if len({r.get('aggregation_identity') for r in parts}) != 1:
        raise ValueError('各子集的模型、评分器或执行配置不同，无法合并总分')
    return combine_native(parts, spec)


def combine_native(parts, spec):
    rule = reduction(spec)
    if rule == 'mean':
        if any(type(p.get('count')) != int or p['count'] <= 0 for p in parts):
            raise ValueError('缺少原生聚合分母')
        total = sum(weighted_sum(p) for p in parts)
        return total / sum(p['count'] for p in parts), 'weighted_native_mean'
    values = []
    for part in parts:
        value = part.get('value')
        if value is None:
            value = part.get('native_total')
        if rule in ('sum', 'min', 'max') and value is not None:
            values.append(numeric(value))
        else:
            values.extend(complete_samples(part))
    return aggregate(values, spec), 'native_aggregate'


def gpu_scope_score(item, spec, scope, groups):
    if 'gpu_score' in item:
        return {'gpu_score': gpu_value(item['gpu_score'], spec)}
    if groups and not all(g.get('sample_results') for g in groups):
        if reduction(spec) not in ('sum', 'min', 'max'):
            raise ValueError('GPU 分科成绩缺少逐题明细或原生聚合所需的分母')
        values = [gpu_value(g['gpu_score'], spec) if 'gpu_score' in g else gpu_detail(g, spec, [g['subset']])[0]
                  for g in groups]
        return {'gpu_score': aggregate(values, spec), 'gpu_score_source': 'subset_aggregate',
                'gpu_subsets': [g['subset'] for g in groups]}
    value, count, subjects = gpu_detail(item, spec, scope)
    return {'gpu_score': value, 'gpu_sample_count': count, 'gpu_subsets': subjects,
            'gpu_score_source': 'sample_aggregate'}


def only_dataset_total(parts, subjects):
    has_total = any(p.get('native_total') is not None for p in parts)
    has_subject = any(p['subset'] in subjects and p.get('value') is not None for p in parts)
    return has_total and not has_subject


def grouped_details(baseline, measured):
    """只有数据集总分可承接 GPU 分科明细时，构造一项数据集范围的比较。"""
    groups = defaultdict(list)
    for item in baseline['scores']:
        groups[item['metric']].append(item)
    for metric, items in groups.items():
        subjects = {item.get('subset') for item in items}
        if None in subjects:
            continue
        parts = [p for p in measured['scores'] if p['metric'] == metric]
        if not only_dataset_total(parts, subjects):
            continue
        samples = [{**s, 'subset': item['subset']} for item in items for s in item.get('sample_results', [])]
        yield {'metric': metric, 'sample_results': samples}, items
