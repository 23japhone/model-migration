"""Token 对齐的客户输入和定向诊断交接。"""
from sys import float_info


DEFAULT_ATOL = {'raw_logits': 0.05, 'processed_scores': 0.001}


def validate_policy(policy):
    if not isinstance(policy, dict) or policy.keys() - DEFAULT_ATOL.keys():
        raise ValueError('token_alignment 只接受 raw_logits.atol、processed_scores.atol')
    for name, entry in policy.items():
        if not isinstance(entry, dict) or set(entry) != {'atol'}:
            raise ValueError(name + ' 只接受 atol')
        value = entry['atol']
        if type(value) not in (int, float) or not 0 <= value <= float_info.max:
            raise ValueError(name + '.atol 须为有限非负数')


def resolve(supplied):
    policy = {} if supplied is None else supplied
    validate_policy(policy)
    return ({name: {'atol': policy.get(name, {}).get('atol', value)} for name, value in DEFAULT_ATOL.items()},
            {name: 'customer' if name in policy else 'default' for name in DEFAULT_ATOL})
