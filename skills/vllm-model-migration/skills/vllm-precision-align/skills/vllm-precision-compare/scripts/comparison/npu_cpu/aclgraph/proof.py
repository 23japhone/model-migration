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
