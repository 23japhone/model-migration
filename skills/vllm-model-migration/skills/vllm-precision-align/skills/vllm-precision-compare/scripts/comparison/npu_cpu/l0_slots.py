"""对模块输出的每个槽位分别判定，保留已核实的偏差和缺件。"""
from dataclasses import dataclass, replace
from decimal import Decimal

from ..tensor.contract import policy
from ..tensor.metrics import metrics
from .l0_data import DATA_ERRORS, children, load


@dataclass
class Missing:
    reason: str


def frozen_policy(spec, source):
    if source.get('format') != 'tensor-tolerances-v1' or spec.get('basis') != 'per_tensor_dtype':
        raise ValueError('未冻结按原件 dtype 的容差')
    if any(spec.get(key) != value for key, value in source.items()):
        raise ValueError('冻结容差与绑定的原始策略不同')
    return {k: policy(v) for k, v in source['by_dtype'].items()}, policy(spec['floating_overrides'])


def limits(actual, defaults, overrides):
    if not actual.tensor.is_floating_point():
        return {'atol': 0, 'rtol': 0}
    dtype = str(actual.tensor.dtype)[6:]
    baseline = defaults.get(dtype, {})
    if {'atol', 'rtol'} - (baseline.keys() | overrides.keys()):
        raise ValueError('冻结策略缺少该张量类型的容差 ' + dtype)
    merged = baseline | overrides
    if 'atol' not in overrides:
        merged['atol'] *= actual.scale
    return merged


def scalar_value(value):
    if isinstance(value, dict):
        return value.get('kind')
    return float(value) if isinstance(value, Decimal) else value


def discrepancy(path, actual, expected):
    return {'slot': path, 'result': 'fail', 'criterion': 'structure', 'actual': actual, 'reference': expected}


def tensor_slot(node, expected, path, thresholds, torch, rows):
    actual = load(node, torch)
    if not torch.is_tensor(expected):
        return discrepancy(path, 'tensor', type(expected).__name__)
    if expected.device.type != 'cpu':
        raise ValueError('模块参考输出必须在 CPU')
    if actual.tensor.dtype != expected.dtype:
        return discrepancy(path, node['dtype'], str(expected.dtype).removeprefix('torch.'))
    if rows and expected.shape==actual.tensor.shape and expected.ndim and expected.shape[0]==rows[0]:
        start = rows[2] if len(rows) > 2 else 0
        window = slice(start, start + rows[1])
        scale = actual.scale[window] if torch.is_tensor(actual.scale) else actual.scale
        actual,expected = replace(actual,tensor=actual.tensor[window],scale=scale),expected[window]
    report = metrics(actual, expected, limits(actual, *thresholds), torch)
    return {'slot': path, 'shape': list(actual.tensor.shape), 'dtype': node['dtype'], **report}


def tree_slots(node, expected, path, thresholds, torch, token_rows):
    items = children(node)
    kind = node['kind']
    typ = {'dict': dict, 'list': list, 'tuple': tuple}[kind]
    if not isinstance(expected, typ):
        return [discrepancy(path, kind, type(expected).__name__)]
    keys = list(items) if typ is dict else list(range(len(items)))
    cpu_keys = set(expected) if typ is dict else set(range(len(expected)))
    rows = [] if set(keys) == set(cpu_keys) else [discrepancy(path, keys, sorted(cpu_keys))]
    for key in keys:
        if key in cpu_keys:
            rows.extend(slots(items[key], expected[key], [*path, key], thresholds, torch, token_rows))
    if not rows:
        rows.append({'slot': path, 'result': 'not_evaluated', 'reason': '空返回结构没有可验证张量'})
    return rows


def slots(node, expected, path, thresholds, torch, token_rows=None):
    try:
        if isinstance(expected, Missing):
            raise ValueError(expected.reason)
        if isinstance(node, dict):
            if node.get('kind') == 'tensor':
                return [tensor_slot(node, expected, path, thresholds, torch, token_rows)]
            return tree_slots(node, expected, path, thresholds, torch, token_rows)
        if isinstance(node, list):
            raise ValueError('输出缺少结构标记')
        actual = scalar_value(node)
        if type(expected) != type(actual) or expected != actual:
            return [discrepancy(path, actual, type(expected).__name__ if torch.is_tensor(expected) or isinstance(expected, (list, tuple, dict)) else expected)]
        return [{'slot': path, 'result': 'pass', 'criterion': 'scalar', 'value': actual}]
    except DATA_ERRORS as error:
        return [{'slot': path, 'result': 'not_evaluated', 'reason': str(error)}]


def conclusion(checks):
    states = {slot['result'] for slot in checks}
    if 'fail' in states:
        return 'fail'
    return 'not_evaluated' if 'not_evaluated' in states else 'pass'
