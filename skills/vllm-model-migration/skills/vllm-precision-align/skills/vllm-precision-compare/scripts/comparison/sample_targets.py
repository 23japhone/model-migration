"""从可比逐题成绩计算与原生聚合分独立的目标。"""
from alignment_contract.sample_agreement import decimal, sample_agreement, validate_policy
from .samples import numeric
from .units import drop_limit, percent_literal


def sample_limit(declared, kind, spec):
    policy = declared.get('sample_policy')
    if policy is None:
        return None
    validate_policy(policy)
    expected = 'max_regression_rate' if kind == 'binary' else 'max_sample_drop'
    if expected not in policy:
        raise ValueError('逐题阈值与原生计分类型不同')
    value = policy[expected]
    if kind == 'binary':
        return decimal(value)
    if spec['unit'] == 'percent':
        return percent_literal(value) * 100 if isinstance(value, str) else decimal(value)
    return drop_limit(value, {**spec, 'threshold_unit':spec.get('threshold_unit', spec['unit'])})


def mark_pair(item, kind, direction, limit):
    if kind == 'binary':
        item['diagnostic'] = item['change'] != 'unchanged'
        return
    delta = numeric(item['npu_minus_gpu'])
    drop = -delta if direction == 'higher' else delta
    item['change'] = 'degraded' if drop > 0 else 'improved' if drop < 0 else 'unchanged'
    item['diagnostic'] = limit is not None and abs(drop) > limit


def assess(row, declared, pairs, spec):
    kind = spec.get('sample_kind')
    try:
        limit = sample_limit(declared, kind, spec) if kind else None
    except ValueError as error:
        for item in pairs['items']:
            mark_pair(item, kind, spec['direction'], None)
        result = sample_agreement(pairs, kind)
        result['reason'] = str(error)
        if result['coverage'] != 'none':
            result['precision_target'] = 'review_required'
        row['reasons'].append(str(error))
        return result
    for item in pairs['items']:
        mark_pair(item, kind, spec['direction'], limit)
    return sample_agreement(pairs, kind, limit)


def missing_samples(declared, reason):
    unmatched = [{'subset':r.get('subset', declared.get('subset')), 'sample_id':r['sample_id'], 'reason':reason}
                 for r in declared['sample_results']]
    count = len(unmatched)
    return {'status':'not_evaluated', 'expected':count, 'matched':0, 'unmatched_count':count, 'items':[],
            'unmatched':unmatched, 'npu_only':[]}
