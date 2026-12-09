"""客户填报的 EvalScope 汇总分和逐题成绩。"""
import math
from decimal import Decimal, InvalidOperation

from alignment_contract.sample_agreement import validate_identity, validate_policy
from ..defaults.policy import unspecified


def name(value, label):
    if not isinstance(value, str) or not value.strip() or value.strip() == '-1':
        raise ValueError(label + ' 须为非空文字')
    return value


def fields(value, required, optional=()):
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if k != 'evidence_kind'}
    if not isinstance(value, dict) or set(required) - value.keys() or value.keys() - {*required, *optional}:
        raise ValueError('GPU 基线字段缺失或未知：' + str(sorted(value) if isinstance(value, dict) else type(value).__name__))
    return dict(value)


def items(value, label):
    if not isinstance(value, list) or not value:
        raise ValueError(label + ' 须为非空数组')
    return value


def number(value):
    if isinstance(value, str) and value.strip().endswith('%'):
        try:
            amount = Decimal(value.strip()[:-1])
        except InvalidOperation as error:
            raise ValueError('百分数格式无效') from error
        if amount.is_finite():
            return amount
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('评分必须为有限数字')
    return value


def optional(value, *keys):
    for key in keys:
        if unspecified(value.get(key)):
            value.pop(key, None)


def unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError(label + ' 不允许重复')
    return values


def sample(row, subset):
    value = fields(row, ('sample_id', 'score'), ('subset',))
    key = value['sample_id']
    if type(key) is not int:
        name(key, 'sample_id')
    if type(value['score']) is not bool:
        number(value['score'])
    if 'subset' in value:
        name(value['subset'], 'sample subset')
        if subset is not None and value['subset'] != subset:
            raise ValueError('明细子集与其分项冲突')
    return value


def score(row):
    value = fields(row, ('metric',), ('subset', 'gpu_score', 'max_drop', 'sample_results', 'sample_policy'))
    name(value['metric'], 'metric')
    optional(value, 'subset', 'max_drop', 'sample_results')
    if 'subset' in value:
        name(value['subset'], 'subset')
    if 'max_drop' in value and number(value['max_drop']) < 0:
        raise ValueError('允许下降量须非负数')
    if 'gpu_score' in value:
        number(value['gpu_score'])
    if 'sample_results' in value:
        if not isinstance(value['sample_results'], list):
            raise ValueError('sample_results 须为数组')
        value['sample_results'] = [sample(r, value.get('subset')) for r in value['sample_results']]
    if 'sample_policy' in value:
        validate_policy(value['sample_policy'])
        if not value.get('sample_results'):
            raise ValueError('sample_policy 需要非空逐题基线')
    if 'gpu_score' not in value and not value.get('sample_results'):
        raise ValueError('成绩至少需要 gpu_score 或非空 sample_results')
    return value


def normalize_baseline(raw):
    value = fields(raw, ('dataset', 'scores'), ('subset_list', 'sample_identity'))
    name(value['dataset'], 'dataset')
    optional(value, 'subset_list')
    if 'subset_list' in value:
        value['subset_list'] = unique([name(s, 'subset') for s in items(value['subset_list'], 'subset_list')], '子集')
    scores = [score(r) for r in items(value['scores'], 'scores')]
    if 'sample_identity' in value:
        validate_identity(value['sample_identity'])
    unique([(s.get('subset'), s['metric']) for s in scores], '指标与分项组合')
    value['scores'] = scores
    return value
