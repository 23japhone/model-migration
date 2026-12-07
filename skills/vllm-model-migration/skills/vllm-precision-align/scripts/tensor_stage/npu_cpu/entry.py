"""直接消费之前签发的逐题请求，执行前沿质量、选题和预测证据重建。"""
from alignment.evidence import bound
from alignment.request import fields, reference
from tensor_stage.diagnostic import collection_request
from tensor_stage.targets import index, upstream
from token_stage.selection import case_key


FORMAT = 'npu-cpu-diagnostic-request-v1'


def stage_request(diagnostic, source):
    fields(diagnostic, ('format', 'case', 'position', 'phase', 'prompt_token_ids', 'prefix_token_ids',
                        'model_identity', 'quality_report', 'comparison', 'predictions', 'triggers', 'protocol',
                        'token_alignment', 'static_conditions', 'hardware', 'collection',
                        'model', 'token_report', 'selection', 'quality_evidence', 'npu_replay', 'tensor_tolerances'), ('prediction_evidence_kind',))
    case_key(diagnostic['case'])
    fields(diagnostic['predictions'], ('gpu', 'npu'))
    for item in (source, diagnostic['selection'], diagnostic['comparison'], *diagnostic['predictions'].values()):
        reference(item)
    if diagnostic['hardware'] != ['npu', 'cpu'] or type(diagnostic['position']) != int or diagnostic['position'] < 1:
        raise ValueError('诊断请求的设备或目标步无效')
    return {'schema_version': '1.0', 'handoff': 'npu_cpu', 'evidence': [],
            'quality_report': diagnostic['quality_report'], 'token_report': diagnostic['token_report'],
            'tensor_alignment': diagnostic['tensor_tolerances']['floating_overrides'], 'diagnostic_request': source}


def check_issued(request):
    source = request['diagnostic_request']
    value = bound(source)
    if value.get('format') != FORMAT:
        raise ValueError('缺少已签发的 NPU/CPU 单题诊断请求')
    quality, token, selected = upstream(request)
    key = case_key(value['case'])
    original = index(token['cases'])[key]
    if original['result'] != 'mismatch' or original['triggers'] != selected[key]['triggers']:
        raise ValueError('诊断请求缺少同题同前文的 Token 首差')
    native = value['npu_replay'].get('native_request')
    if native and 'ordinary_sources' not in quality['evidence']:
        refs = quality['evidence']
        archived = bound(refs.get('verification') or refs['receipt']).get('inputs', {})
        if native != archived.get('expected', archived):
            raise ValueError('单题 NPU 重放协议不属于首轮回执')
        request = {**request, 'native_request': native}
    if 'diagnostic_capture_deployment' in value['npu_replay']:
        request = {**request,'diagnostic_capture_deployment':value['npu_replay']['diagnostic_capture_deployment']}
    expected = collection_request({'quality': quality, 'request': request}, original, value['case'])
    if {k: v for k, v in value.items() if k != 'prediction_evidence_kind'} != expected:
        raise ValueError('诊断请求与上游签发的模型、前文、首差或容差不符')
    return quality, {**token, 'cases': [original]}, selected
