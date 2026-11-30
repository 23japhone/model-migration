"""将已核对的 rank 本地存储定位到全局分片或注意力 head，保留副本和部分和身份。"""
from collections import Counter

from ..contract import natural, numbers
from ..tolerance import Captured


def positive(value):
    return natural(value) and value > 0


def head_ids(value, size):
    if not positive(size) or not numbers(value) or not value or len(set(value)) != len(value) or max(value) >= size:
        raise ValueError('head 编号或全局 head 数量无效')
    return value


def interval(layout):
    kind, axis = layout['kind'], layout['axis']
    start, stop, total = [layout[k] for k in ('start','stop','global_size')]
    if not natural(start) or not positive(stop) or not positive(total) or not start < stop <= total:
        raise ValueError('逻辑分片区间无效')
    if kind == 'partial' and layout.get('reduction') != 'sum':
        raise ValueError('部分贡献缺少已知 sum 归约语义')
    width = stop - start if kind == 'shard' else None
    return [((kind, axis, total, start, stop), width)]


def groups(layout):
    kind = layout['kind']
    if kind == 'replicated' and set(layout) == {'kind'}:
        return [(('replicated',), None)]
    axis = layout['axis']
    if not natural(axis):
        raise ValueError('逻辑张量轴无效')
    if kind in ('shard','partial'):
        return interval(layout)
    dim = layout['head_dim']
    if not positive(dim):
        raise ValueError('head_dim 无效')
    if kind == 'heads':
        fields = [('head','heads','num_heads')]
    elif kind == 'packed_qkv':
        fields = [('q','q','num_q_heads'), ('k','k','num_kv_heads'), ('v','v','num_kv_heads')]
    else:
        raise ValueError('未知逻辑分片种类：' + str(kind))
    result = []
    for label, key, count in fields:
        ids = head_ids(layout[key], layout[count])
        result.extend(((kind, axis, dim, label, layout[count], head), dim) for head in ids)
    return result


def complete(keys):
    first = next(iter(keys))
    if first[0] in ('shard','partial'):
        stop = 0
        for key, count in sorted(keys.items()):
            if key[:3] != first[:3] or count != 1 or key[3] != stop:
                raise ValueError('计划的分片区间重叠、缺失或轴不一致')
            stop = key[-1]
        if stop != first[2]:
            raise ValueError('计划分片没有覆盖完整逻辑范围')
    elif first[0] in ('heads','packed_qkv'):
        check_heads(keys, first)
    elif list(keys) != [('replicated',)]:
        raise ValueError('同一槽位混用了不同的 TP 布局')


def check_heads(keys, first):
    series = {}
    for key in keys:
        if key[:3] != first[:3]:
            raise ValueError('head 计划使用了不同的种类、轴或宽度')
        series.setdefault(key[3], set()).add(key)
    for label, group in series.items():
        count = next(iter(group))[4]
        if len(group) != count or any(key[4] != count for key in group):
            raise ValueError(label + ' 的全局 head 范围缺失或不一致')
        if label == 'q' and any(keys[key] != 1 for key in group):
            raise ValueError('packed Q head 的归属重复')


def planned(slot, side, size):
    layouts = slot['tp_layout'][side]
    if not isinstance(layouts, list) or len(layouts) != size:
        raise ValueError(side + ' 缺少逐 rank 的逻辑布局')
    keys = Counter(key for layout in layouts for key, _ in groups(layout))
    complete(keys)
    return keys


def describe(key):
    kind = key[0]
    if kind == 'replicated':
        return {'kind':kind}
    if kind in ('shard','partial'):
        _, axis, total, start, stop = key
        spec = {'kind':kind, 'axis':axis, 'global_size':total, 'start':start, 'stop':stop}
        if kind == 'partial':
            spec['reduction'] = 'sum'
        return spec
    _, axis, dim, component, total, head = key
    return {'kind':kind, 'axis':axis, 'head_dim':dim, 'component':component, 'num_heads':total, 'head':head}


def split(tensor, layout, torch):
    parts = groups(layout)
    if parts[0][1] is None:
        return [(parts[0][0], tensor)]
    axis = layout['axis']
    widths = [width for _, width in parts]
    if axis >= tensor.tensor.ndim or tensor.tensor.shape[axis] != sum(widths):
        raise ValueError('实际分片形状不能对应计划中的轴、区间或 head 范围')
    results, start = [], 0
    for key, width in parts:
        scale = tensor.scale.narrow(axis, start, width) if torch.is_tensor(tensor.scale) else tensor.scale
        value = Captured(tensor.tensor.narrow(axis, start, width), scale, tensor.scale_issue)
        results.append((key, value))
        start += width
    return results
