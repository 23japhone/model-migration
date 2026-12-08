"""为一个已选 L1 通信调用保留实际 TP 各成员输入，允许只选择部分 rank。"""
from collections import Counter

from ...diagnostic.w8a8_tp import operation, tp_group
from .quantization.capture import storage

REDUCE = 'vllm.all_reduce.default'
GATHER = 'vllm.all_gather.default'
OPERATORS = {REDUCE:'all_reduce', GATHER:'all_gather'}


def argument(args, kwargs, index, key):
    return args[index] if len(args) > index else kwargs.get(key)


def group(args, kwargs, operator=REDUCE):
    tp = tp_group()
    name = argument(args, kwargs, 1 if operator == REDUCE else 3, 'group_name')
    if name != tp.unique_name:
        return None
    return {'name':name,'ranks':list(tp.ranks),'rank':tp.rank_in_group}


def observe(owner, binding, path, operator, func, args, kwargs):
    identity = object()
    value = argument(args, kwargs, 0, 'tensor')
    try:
        actual = group(args, kwargs, operator)
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        actual = None
    fields = {'input':value,'group':actual}
    if operator == GATHER:
        fields.update(dim=argument(args, kwargs, 1, 'dim'),size=argument(args, kwargs, 2, 'world_size'))
    owner.event(binding,path,'w8a8_input',operator=operator,fields=fields,
                links={'input':storage(value)},call_id=identity)
    output = func(*args, **kwargs)
    owner.event(binding,path,'w8a8_output',operator=operator,fields={'output':output},
                links={'output':storage(output)},call_id=identity)
    return output


def bind_w8a8(tp, calls):
    if len(calls) != 1:
        raise ValueError('W8A8 原图没有唯一的模块通信调用')
    call, = calls
    values = call['inputs']
    cfg = values['group']
    if (OPERATORS[call['operator']] != operation(tp) or not cfg
            or (cfg['rank'], cfg['ranks']) != (tp['rank'], list(range(tp['size'])))):
        raise ValueError('W8A8 原图通信的类型或实际 TP 组不符')
    value = values['input']
    if call['operator'] == GATHER:
        dim, size = values['dim'], values['size']
        if size != tp['size'] or dim not in (-1, value.ndim-1):
            raise ValueError('W8A8 原图列并行需要按 TP 成员沿最后一维收集')
    if call['input_links']['input'] is None:
        raise ValueError('W8A8 原图通信缺少本地输入')
    return call


def witnesses(owner,row,snap):
    if not any((t['module_path'],t['occurrence'])==(row['module_path'],row['occurrence']) for t in owner.plan['targets']):
        return
    counts = Counter()
    for item in row['apis']:
        if item['operator'] != REDUCE or 'args' not in item:
            continue
        index = counts[REDUCE]
        counts[REDUCE] += 1
        item['collective_index'] = index
        cfg = item.get('group')
        if not cfg or cfg['rank']!=owner.rank:
            continue
        operands = item['args']
        value = operands[0] if operands else item['kwargs']['tensor']
        owner.frame.setdefault('graph_collectives',[]).append({'module_path':row['module_path'],
            'occurrence':row['occurrence'],'collective_index':index,'execution':item['execution'],
            'operator':REDUCE,'group':cfg,'input':snap.tree(value)})
