"""从有效成员行和 packed Token 范围校验一份 GPU 前向布局。"""

BATCH_KEYS = ('batch_members', 'batch_row', 'token_range', 'packed_logits_index', 'batch_num_tokens')


def layout(frame):
    members, row = frame['batch_members'], frame['batch_row']
    if not isinstance(members, list) or not all(isinstance(key, str) and key for key in members):
        raise ValueError('GPU 批次成员身份无效')
    if type(row) is not int or not 0 <= row < len(members) or len(set(members)) != len(members):
        raise ValueError('GPU 成员行越界或批内身份重复')
    if members[row] != frame['trace_id']:
        raise ValueError('GPU 成员列表与实际请求行不同')
    check_tokens(frame)
    keys = (*BATCH_KEYS, 'input_ids', 'positions', 'forward_id', 'forward_index', 'trace_id', 'internal_id', 'output_index')
    return tuple(frame[key] for key in keys)


def check_tokens(frame):
    start, end = frame['token_range']
    total, logits = frame['batch_num_tokens'], frame['packed_logits_index']
    if not all(type(i) is int for i in (start, end, logits, total)) or not 0 <= start < end <= total:
        raise ValueError('GPU packed Token 范围越界')
    count = end - start
    if (count != len(frame['positions']) or count != len(frame['input_ids']) or logits != end - 1
            or frame['logits_indices'] != [count - 1] or frame.get('count', count) != count):
        raise ValueError('GPU 采样行与成员有效 Token 范围不同')
