"""按物理请求行选择该成员实际消费的操作数。"""


def sequence_length(args, names, index, cumulative=False, default=None):
    for name in names:
        if name in args:
            values = args[name]
            end = int(values[index])
            return end - int(values[index - 1]) if cumulative and index else end
    if default is None:
        raise ValueError('实际注意力读取缺少长度')
    return default


def check_slots(owner, physical):
    frame = getattr(owner, 'frame', {}) or {}
    count = len(frame.get('batch_layout', []))
    if count:
        slots = physical.reshape(-1)[:count].tolist()
        if len(slots) != count or len(set(slots)) != count:
            raise ValueError('GDN 的有效成员与实际状态行无法一一对应')


def state_inputs(owner, row, window):
    operator = row.get('state_operator')
    if operator in (None, 'ascend.attention_backend'):
        return
    args = list(row['raw_args'])
    index = row['member_row']
    if operator.startswith('ascend.gdn_'):
        check_slots(owner, args[4 if operator == 'ascend.gdn_conv' else 8])
    if operator == 'ascend.kv_write':
        args[:3] = [v[window] for v in args[:3]]
    elif operator == 'ascend.gdn_conv':
        args[0] = args[0][window]
        args[3] = args[3][index]
        args[4] = args[4][index:index+1]
        args[6] = args[6][index:index+1]
    else:
        spans = [r['token_range'] for r in owner.frame.get('batch_layout', [])] or [row['token_range']]
        lengths = args[10].reshape(-1)
        count = window.stop - window.start
        bounds = [0, *(end for _, end in spans)]
        actual = lengths[:len(bounds)].tolist()
        if operator == 'ascend.gdn_recurrent':
            per_request = [0, *(end-start for start,end in spans)]
            if actual != per_request:
                raise ValueError('GDN 递归内核的成员长度与实测行不同')
        elif actual != bounds:
            raise ValueError('GDN chunk 的有效 Token 范围与实测成员不同')
        args[:5] = [v[window] for v in args[:5]]
        args[5] = args[5][index]
        args[8] = args[8][index:index+1]
        args[10] = lengths.new_tensor([0, count])
    row['raw_args'] = tuple(args)
    row['apis'][-1]['args'] = row['raw_args']
