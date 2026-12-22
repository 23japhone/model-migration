"""逐题目标的公开输入、配对统计和结果判定规则。"""
from decimal import Decimal, InvalidOperation
import re


STATES = ('fail', 'review_required', 'pass', 'not_evaluated')
BINARY_CHANGES = ('unchanged', 'correct_to_wrong', 'wrong_to_correct')
NUMERIC_CHANGES = ('unchanged', 'degraded', 'improved')


def decimal(value):
    if type(value) not in (int, float, Decimal):
        raise ValueError('逐题阈值必须为有限数字')
    value = Decimal(str(value))
    if not value.is_finite() or value < 0:
        raise ValueError('逐题阈值必须为有限非负数字')
    return value


def validate_policy(value):
    keys = ('max_regression_rate', 'max_sample_drop')
    if not isinstance(value, dict) or len(value) != 1 or value.keys() - set(keys):
        raise ValueError('sample_policy 须声明一个适用于指标的逐题阈值')
    if 'max_regression_rate' in value:
        if decimal(value['max_regression_rate']) > 1:
            raise ValueError('max_regression_rate 须在 0 到 1 之间')
    else:
        limit = value['max_sample_drop']
        if isinstance(limit, str) and limit.endswith('%'):
            try:
                decimal(Decimal(limit[:-1]))
            except InvalidOperation as error:
                raise ValueError('无效逐题百分比阈值') from error
        else:
            decimal(limit)


def subset_name(value):
    if (not isinstance(value, str) or not 1 <= len(value) <= 128 or not value[0].isalnum()
            or any(not (c.isalnum() or c in '_.-') for c in value)):
        raise ValueError('子集须为安全单层名称')


def validate_identity(value):
    if (not isinstance(value, dict) or set(value) != {'scheme', 'subsets'}
            or value['scheme'] != 'native_index' or not isinstance(value['subsets'], dict) or not value['subsets']):
        raise ValueError('sample_identity 须声明 native_index 及各子集摘要')
    for subset, proof in value['subsets'].items():
        subset_name(subset)
        if (not isinstance(proof, dict) or set(proof) != {'dataset_sha256', 'selection_sha256'}
                or not all(isinstance(v, str) and re.fullmatch('[a-f0-9]{64}', v) for v in proof.values())):
            raise ValueError('native_index 须绑定数据与选样 SHA256')


def verdict(outcomes):
    states = set(outcomes)
    return next((state for state in STATES if state in states), 'not_evaluated')


def with_required_samples(target, agreement):
    if agreement is None:
        return target
    samples = agreement['precision_target']
    if samples == 'not_evaluated' and target == 'pass' and (
            agreement['coverage'] != 'complete' or agreement.get('reason')):
        return 'review_required'
    return verdict((target, samples))


def report_target(scores):
    target = verdict(row['precision_target'] for row in scores)
    if target == 'pass' and any(row.get('sample_agreement', {}).get('precision_target') == 'not_evaluated'
                                and row.get('sample_agreement', {}).get('coverage') != 'complete'
                                for row in scores):
        return 'review_required'
    return target


def sample_agreement(pairs, kind, limit=None):
    changes = BINARY_CHANGES if kind == 'binary' else NUMERIC_CHANGES
    counts = dict.fromkeys(changes, 0)
    for pair in pairs['items']:
        counts[pair['change']] += 1
    matched, expected = pairs['matched'], pairs['expected']
    coverage = 'none' if matched == 0 else 'complete' if matched == expected else 'partial'
    result = {'sample_kind': kind, 'coverage': coverage, 'expected': expected, 'matched': matched,
              'unmatched_count': expected - matched, **counts}
    if kind == 'binary':
        regressed = counts['correct_to_wrong']
        result['regression_rate'] = Decimal(regressed) / matched if matched else None
        result['discordant_ratio'] = Decimal(matched - counts['unchanged']) / matched if matched else None
    if limit is not None:
        result['threshold'] = {('max_regression_rate' if kind == 'binary' else 'max_sample_drop'): limit}
    result['precision_target'] = agreement_target(result, pairs['items'], limit)
    return result


def agreement_target(result, items, limit):
    if result['coverage'] == 'none':
        return 'not_evaluated'
    if result['sample_kind'] == 'numeric' and limit is not None:
        if any(item.get('diagnostic') and item['change'] == 'degraded' for item in items):
            return 'fail'
    if result['coverage'] == 'partial':
        return 'review_required'
    if result['sample_kind'] == 'binary':
        regressed = result['correct_to_wrong']
        if limit is not None and regressed > limit * result['matched']:
            return 'fail'
        return 'review_required' if regressed else 'pass'
    return 'not_evaluated' if limit is None else 'pass'


def check_agreement(pairs, result, direction):
    kind, items = result['sample_kind'], pairs['items']
    if kind not in (None, 'binary', 'numeric') or kind is None and items:
        raise ValueError('逐题统计缺少计分类型')
    check_coverage(pairs)
    check_changes(items, kind, direction, 'threshold' in result)
    limit = result.get('threshold')
    if limit is not None:
        validate_policy(limit)
        expected_key = 'max_regression_rate' if kind == 'binary' else 'max_sample_drop'
        limit = decimal(limit[expected_key])
    expected = sample_agreement(pairs, kind, limit)
    if 'reason' in result and expected['coverage'] != 'none':
        expected['precision_target'] = 'review_required'
    expected.pop('threshold', None)  # 已校验单位和阈值，JSON 投影可能已经转成 float。
    for key, value in expected.items():
        actual = result.get(key)
        if isinstance(value, Decimal) and isinstance(actual, (float, int)):
            value = float(value)
        if actual != value:
            raise ValueError('逐题统计与配对证据不同：' + key)


def check_coverage(pairs):
    expected, matched = pairs['expected'], pairs['matched']
    if (type(expected) is not int or type(matched) is not int
            or not 0 <= matched == len(pairs['items']) <= expected
            or expected - matched != len(pairs['unmatched'])):
        raise ValueError('逐题统计覆盖数量不同')


def check_changes(items, kind, direction, threshold):
    used = set()
    for item in items:
        identity = item['subset'], item['sample_id']
        if identity in used or type(item.get('diagnostic')) is not bool:
            raise ValueError('配对题号重复或缺少诊断依据')
        used.add(identity)
        if kind == 'binary':
            check_binary_change(item)
        else:
            check_numeric_change(item, direction, threshold)


def check_binary_change(item):
    left, right = item['gpu_score'], item['npu_score']
    change = {(1, 0):'correct_to_wrong', (0, 1):'wrong_to_correct'}.get((left, right), 'unchanged')
    if left not in (0, 1) or right not in (0, 1) or (item['change'], item['diagnostic']) != (
            change, change != 'unchanged'):
        raise ValueError('二元翻转与原生配对分数不同')


def check_numeric_change(item, direction, threshold):
    delta = item['npu_minus_gpu']
    if direction not in ('higher', 'lower') or type(delta) not in (float, int, Decimal):
        raise ValueError('数值逐题分差或方向无效')
    drop = -delta if direction == 'higher' else delta
    change = 'degraded' if drop > 0 else 'improved' if drop < 0 else 'unchanged'
    if item['change'] != change or (item['diagnostic'] and (not threshold or not drop)):
        raise ValueError('数值逐题差异与已报告的方向或判据不同')
