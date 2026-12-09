"""复核 L0、L1 图执行及重新捕图的数值与结构证明。"""
from pathlib import Path
import sys

from ...evidence import bound
sys.path.insert(0,str(Path(__file__).resolve().parents[8] / 'scripts'))
from migration_contracts.graph_equivalence import compare, same_deployment


def checked(ref):
    return bound(ref).value


def check(capture,diagnostic):
    replay = diagnostic['npu_replay']
    original,current = replay['original_graph_trace'],capture['graph_trace']
    left,right = checked(original),checked(current)
    origin = diagnostic['model']['deployment']
    same = same_deployment(origin,replay.get('diagnostic_capture_deployment',origin),checked)
    results = compare(left,right,diagnostic['position'],same,checked)
    if capture['reproduction'].get('graph_equivalence') != {**results,'original':original,'observed':current}:
        raise ValueError('图拓扑或重新捕图来源与复现回执不同')
    position = capture['position']
    target, = [f for f in right['forwards'] if f['output_index']==position-1]
    if (target['forward_id']!=capture['forward_id'] or right['output_ids'][position-1]!=capture['prediction']['token_id']
            or left['output_ids']!=checked(diagnostic['predictions']['npu'])['output_token_ids']):
        raise ValueError('图前向与实际采样不符')
    if capture.get('w8a8_mode'):
        validate_w8a8_rows(capture, results['mode'], target['ranks'])


def validate_w8a8_rows(capture, mode, ranks):
    replays = {rank['rank']:{(e['graph_id'],e['ordinal']) for e in rank['replays']} for rank in ranks}
    for row in capture['modules']:
        validate_w8a8_row(row, capture, mode, replays)
        for peer in row.get('w8a8_collective_peers', []):
            validate_w8a8_row(peer, capture, mode, replays)


def validate_w8a8_row(row, capture, mode, replays):
    call = row.get('w8a8')
    if call is None:
        return
    if (call.get('graph'),call.get('mode')) != (mode,capture['w8a8_mode']):
        raise ValueError('W8A8 模块调用的原图模式或量化配方不一致')
    if row['forward_id'] != capture['forward_id']:
        raise ValueError('W8A8 模块或通信同伴来自其它前向')
    actual = replays[row['rank']]
    for name in ('quantize','matmul','collective'):
        if call.get(name) and not execution_matches(call[name]['execution'], actual, capture['forward_id'], mode):
            raise ValueError('W8A8 算子缺少本次目标接受步的实际 rank 图位置')


def execution_matches(source, replays, forward, mode):
    if source['kind'] == 'outside_graph':
        return mode == 'PIECEWISE' and source['forward_id'] == forward
    return source['kind'] == 'graph' and (source['graph_id'],source['ordinal']) in replays
