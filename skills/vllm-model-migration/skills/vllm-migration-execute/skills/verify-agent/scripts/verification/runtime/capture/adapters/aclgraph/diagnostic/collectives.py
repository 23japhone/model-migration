"""为一个已选 L1 通信调用保留实际 TP 各成员输入，允许只选择部分 rank。"""
from collections import Counter

REDUCE = 'vllm.all_reduce.default'


def group(args, kwargs):
    from vllm.distributed import get_tp_group
    tp = get_tp_group()
    name = args[1] if len(args)>1 else kwargs.get('group_name')
    if name != tp.unique_name:
        return None
    return {'name':name,'ranks':list(tp.ranks),'rank':tp.rank_in_group}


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
