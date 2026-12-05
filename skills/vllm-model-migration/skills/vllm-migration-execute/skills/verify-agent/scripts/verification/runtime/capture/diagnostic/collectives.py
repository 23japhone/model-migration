"""将 L1 目标通信与同一实际前向的 TP 全员输入按调用序号配对。"""
from collections import defaultdict
from pathlib import Path

from ....evidence import read_bound
from .graph import execution


def inputs(frames, fid, size):
    from .seal import locate
    observed = defaultdict(dict)
    for ref in frames:
        frame = read_bound(ref)
        rank = frame['rank']
        if frame['forward_id']!=fid:
            raise ValueError('通信输入来自其它前向')
        events = {(e['graph_id'],e['ordinal']) for e in frame['replays']}
        for item in frame.get('graph_collectives',[]):
            execution(item['execution'],events,fid)
            group = item['group']
            key = (item['module_path'],item['occurrence'],item['operator'],item['collective_index'],group['name'])
            if group['ranks']!=list(range(size)) or group['rank']!=rank or rank in observed[key]:
                raise ValueError('通信输入重复或不属于同一纯 TP 组')
            observed[key][rank] = locate(item['input'],Path(ref['path']).parent)
    return observed


def attach(plan, modules, frames, fid, size):
    if 'original_graph_trace' not in plan or plan['level'] != 'L1':
        return
    observed = inputs(frames,fid,size)
    for row in modules:
        for api in row.get('graph_apis',[]):
            if api['operator']!='vllm.all_reduce.default' or not api.get('group'):
                continue
            key = (row['module_path'],row['occurrence'],api['operator'],api['collective_index'],api['group']['name'])
            ranks = observed.get(key,{})
            if ranks.keys()==set(range(size)):
                api['peer_inputs'] = [ranks[r] for r in range(size)]
