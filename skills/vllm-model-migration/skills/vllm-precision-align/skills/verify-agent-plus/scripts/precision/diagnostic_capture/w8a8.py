"""Check the frozen W8A8 recipe against the NPU deployment before capture."""
from migration_contracts import w8a8
from migration_contracts.graph_mode import MODES, declared
from migration_contracts.w8a8_tp import peer_targets
from ..evidence import bound


def bind(diagnostic, observed, topology, request):
    mode = diagnostic['model'].get('w8a8_mode')
    if mode is None:
        return {}
    if mode not in w8a8.MODES or mode != w8a8.deployed_mode(observed['handoff']['model']):
        raise ValueError('W8A8 诊断配方与当前部署不符')
    command = observed['identity']['server_command']
    from migration_contracts.quantization import compute_dtype
    if compute_dtype(command) != 'bfloat16' or observed['handoff']['resource']['kind'] != 'docker':
        raise ValueError('W8A8 Dense 诊断需要 BF16 和已验收的 Docker 服务')
    result = {'w8a8_mode':mode}
    source = diagnostic['npu_replay'].get('original_graph_trace')
    if source:
        trace = bound(source)
        if (trace['requested_mode'] not in MODES or declared(command) != trace['requested_mode']
                or trace['tp_size'] != topology['tp_size'] or topology['tp_size'] not in (1, 2, 4, 8)):
            raise ValueError('W8A8 图诊断需要与原图一致的 FULL 或 PIECEWISE 及 TP1、TP2、TP4 或 TP8')
    elif '--enforce-eager' not in command:
        raise ValueError('W8A8 Eager 诊断要求实际启动命令启用 Eager')
    if topology['tp_size'] > 1 and request['level'] == 'L1':
        report = bound(request['l0_report'])
        peers = peer_targets(request['targets'], report, bound(report['capture']))
        if peers:
            result['w8a8_peers'] = peers
    return result
