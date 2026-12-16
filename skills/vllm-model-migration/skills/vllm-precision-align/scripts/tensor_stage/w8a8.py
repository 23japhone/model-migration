"""Bind the W8A8 diagnostic to the verified deployment and native GPU prediction."""
from alignment.evidence import bound
from migration_contracts.graph_equivalence import layout
from migration_contracts.graph_mode import MODES as GRAPH_MODES, declared
from migration_contracts.w8a8 import CUDA_SCHEME, METHOD, deployed_mode
from token_stage.cpu_model import verified_deployment


def freeze(deployment, records, model, gpu_source, position):
    report = verified_deployment(deployment)
    mode = deployed_mode(report['inputs']['model'])
    if mode is None:
        return
    gpu, npu = records['gpu'], records['npu']
    engine = gpu.get('gpu_engine', {})
    profile = engine.get('w8a8', {})
    actual = (engine.get('quantization'), engine.get('dtype'), profile.get('mode'),
              profile.get('scheme'), profile.get('model_identity'))
    expected = (METHOD, 'torch.bfloat16', mode, CUDA_SCHEME, model['model_identity'])
    if actual != expected or not profile.get('layers') or not gpu.get('native_forwards'):
        raise ValueError('GPU 目标预测缺少同配方的 W8A8 BF16 Dense worker 或实际前向证据')
    verify_members(gpu, profile, gpu_source)
    verify_npu_graph(report, npu, position)
    handoff = bound({'path':report['evidence']['handoff'], 'sha256':report['detailed_report']['handoff_sha256']})
    if handoff.get('resource', {}).get('kind') == 'docker':
        model['w8a8_mode'] = mode


def verify_npu_graph(report, record, position):
    command = report['inputs'].get('service', {}).get('command', [])
    configured = declared(command)
    source = record.get('graph_trace')
    if configured in (None,'NONE') and source is None:
        return
    if configured not in GRAPH_MODES or not source:
        raise ValueError('W8A8 目标步缺少已声明模式的 NPU 图轨迹')
    trace = bound(source)
    mode, size, _ = layout(trace, position, True, bound)
    if (mode != configured or size not in (1, 2, 4, 8) or size != record.get('topology', {}).get('tp_size', 1)
            or trace['output_ids'] != record['output_token_ids']):
        raise ValueError('W8A8 图诊断需要同一实际出词的单机 TP1、TP2、TP4 或 TP8 原图轨迹')


def verify_members(gpu, profile, source):
    from token_stage.gpu_forwards import verify
    size = gpu['topology']['tp_size']
    if size > 1:
        layers = profile.get('rank_layers')
        if not isinstance(layers, list) or len(layers) != size or any(not rank for rank in layers):
            raise ValueError('GPU W8A8 预测缺少逐 rank 的有效量化层证据')
        if sorted({path for rank in layers for path in rank}) != profile['layers']:
            raise ValueError('GPU W8A8 各 rank 层清单与总记录不同')
    _, gaps = verify(gpu, source)
    if gaps:
        raise ValueError('GPU W8A8 目标预测未核实全部 rank：' + '、'.join(gaps))
