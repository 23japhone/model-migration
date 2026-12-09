"""统一客户质量阈值、逐题评分和原生计量单位。"""
from decimal import Decimal, InvalidOperation

from .samples import numeric


def percent_literal(value):
    if not isinstance(value, str) or not value.strip().endswith('%'):
        raise ValueError('百分数须带 %')
    try:
        return numeric(Decimal(value.strip()[:-1])) / 100
    except InvalidOperation as error:
        raise ValueError('无效百分数') from error


def gpu_value(value, spec):
    if isinstance(value, str):
        if spec['unit'] != 'ratio':
            raise ValueError('该指标不使用百分比单位')
        ratio = percent_literal(value)
        if spec.get('bounded_ratio') and not 0 <= ratio <= 1:
            raise ValueError('有界比例分数须在 0% 到 100% 之间')
        return ratio
    value = numeric(value)
    if spec.get('bounded_ratio'):
        if not 0 <= value <= 100:
            raise ValueError('有界比例分数须在 0 到 1 或 0 到 100 之间')
        if value > 1:
            return value / 100
    return value


def gpu_sample(value, spec):
    if type(value) is bool and spec['sample_kind'] == 'binary':
        return int(value)
    return gpu_value(value, spec)


def drop_limit(value, spec):
    if isinstance(value, str):
        if spec['unit'] != 'ratio':
            raise ValueError('该指标的阈值不使用百分比单位')
        return percent_literal(value)
    limit = numeric(value)
    return limit / 100 if spec['threshold_unit'] == 'percent' else limit


def declaration(item, spec, groups):
    origins = groups or [item]
    if not all('max_drop' in group for group in origins):
        return item
    limits = {drop_limit(group['max_drop'], spec) for group in origins}
    if len(limits) == 1:
        return {**item, 'target': {'max_drop': limits.pop()}}
    return item


def percent_part(result):
    for key in ('value', 'native_total', 'native_sum'):
        if result.get(key) is not None:
            result[key] = Decimal(str(result[key])) / 100
    samples = [{**s, 'score': numeric(s['score']) / 100} for s in result['samples']]
    result['samples'] = samples
    if result['selector']['name'].casefold() in ('acc', 'accuracy', 'exact_match') and all(
            s['score'] in (0, 1) for s in samples):
        result['sample_kind'] = 'binary'


def normalized_part(part, protocol):
    result = {**protocol, **part}
    unit = result['native_unit'] = result['unit']
    if unit not in ('ratio', 'percent'):
        return result
    bounds = result.get('value_range')
    if bounds:
        result['bounded_ratio'] = bounds['min'] >= 0 and bounds['max'] <= (100 if unit == 'percent' else 1)
    else:
        result['bounded_ratio'] = (result['sample_kind'] == 'binary' or unit == 'percent' or
                                   result['selector']['name'].casefold() in
                                   {'acc', 'accuracy', 'f1', 'precision', 'recall', 'exact_match', 'pass_rate'})
    result['unit'] = 'ratio'
    if unit == 'percent':
        percent_part(result)
    return result
