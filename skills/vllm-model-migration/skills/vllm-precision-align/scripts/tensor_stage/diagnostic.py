"""为同前文首差冻结 NPU/CPU 采集输入，等待后续逐算子诊断。"""
from alignment.evidence import EvidenceError, bound, ref, safe, write
from alignment.request import release_skill
from token_stage.bundles import DATA_ERRORS
from token_stage.cpu_model import model_binding
from token_stage.native import ordinary_replay, ordinary_requests
from .targets import prediction_target
from . import w8a8


def replay_binding(quality, request, target, records, measurement):
    refs = quality['evidence']
    subset = target['case']['subset']
    native = request.get('native_request')
    source = refs.get('receipt')
    topology = measurement.get('topology')
    if 'ordinary_sources' in refs:
        native = ordinary_requests(refs)[subset]
        original = ordinary_replay(refs, subset, native)
        source = refs['ordinary_sources'][subset]
        details = bound(refs['verification'])['detailed_report']
        target['protocol'] = native['protocol']
        target['static_conditions'] = details['static_by_subset'][subset]
        topology = original['detailed_report'].get('topology', topology)
    replay = {'quality_measurement': refs['measurement'], 'receipt': source,
              'prediction': target['predictions']['npu'], 'topology': records['npu'].get('topology') or topology}
    model = {'model_identity': target['model_identity'], 'source': refs['measurement']}
    if native is not None:
        if native['protocol']['model_identity'] != target['model_identity']:
            raise ValueError('NPU 重放请求与首轮测量的模型身份不符')
        replay['native_request'] = native
        binding = model_binding({'native_request': native}, quality, target)
        model.update({k: binding[k] for k in ('root', 'files', 'weight_files')},
                     deployment=native['measurement']['deployment'])
        w8a8.freeze(model['deployment'], records, model, target['predictions']['gpu'], target['position'])
    if 'continuous_batching' in records['npu']:
        replay['prediction_batch'] = records['npu']['continuous_batching']
    if 'graph_trace' in records['npu']:
        replay['original_graph_trace'] = records['npu']['graph_trace']
        if 'diagnostic_capture_deployment' in request:
            replay['diagnostic_capture_deployment'] = request['diagnostic_capture_deployment']
    elif 'diagnostic_capture_deployment' in request:
        raise ValueError('单独的诊断服务要求原始预测带有实际图轨迹')
    return replay, model


def collection_request(context, original, case):
    quality, request = context['quality'], context['request']
    target, measurement, records = prediction_target(quality, request, case, original)
    replay, model = replay_binding(quality, request, target, records, measurement)
    dtype_policy = ref(release_skill('vllm-precision-compare') / 'assets/tensor-tolerances.json')
    fields = ('case', 'position', 'phase', 'prompt_token_ids', 'prefix_token_ids', 'model_identity',
              'quality_report', 'comparison', 'predictions', 'triggers', 'protocol',
              'token_alignment', 'static_conditions')
    collection = {'module': {'npu': 'msprobe_L0', 'reference': 'same_module_cpu_forward'},
                  'operator': {'scope': 'mismatching_modules', 'npu': 'msprobe_L1', 'reference': 'acc_check_cpu'},
                  'uncovered_or_fused': 'pending_localization'}
    if 'original_graph_trace' in replay:
        collection = {'module':{'npu':'graph_boundary','reference':'same_input_cpu'},
                      'operator':{'scope':'mismatching_modules','npu':'graph_observed_api',
                                  'reference':'same_input_cpu','isolated_replay':'acc_check'},
                      'uncovered_or_fused':'pending_localization'}
    tolerances = {**bound(dtype_policy), 'source': dtype_policy, 'basis': 'per_tensor_dtype',
                  'floating_overrides': request.get('tensor_alignment', {})}
    return {**{key: target[key] for key in fields}, 'format': 'npu-cpu-diagnostic-request-v1',
            'hardware': ['npu', 'cpu'], 'collection': collection, 'model': model, 'token_report': request['token_report'],
            'selection': bound(request['token_report'])['selection'], 'quality_evidence': quality['evidence'],
            'npu_replay': replay, 'tensor_tolerances': tolerances}


def prepare_case(context, original, selected, folder):
    case = {key: selected[key] for key in ('subset', 'sample_id')}
    row = {**case, 'source_result': original['result'], 'result': 'not_triggered', 'target_status': 'not_evaluated'}
    if original['result'] != 'mismatch':
        return row
    try:
        if original.get('triggers') != selected['triggers']:
            raise ValueError('比较题目的来源与冻结选题不同')
        source = context['request'].get('diagnostic_request')
        if source is None:
            diagnostic = collection_request(context, original, case)
            from .npu_cpu.reuse import issued_request
            source = issued_request(context['sources'], diagnostic)
            if source is None:
                path = folder / 'npu-cpu-diagnostic-request.json'
                write(path, diagnostic)
                source = ref(path)
        from .npu_cpu.workflow import diagnose
        row.update(diagnostic_request=source, position=original['first_anomalous_token'])
        row.update(diagnose(folder, source, context['run_id']))
    except EvidenceError:
        raise
    except (*DATA_ERRORS, IndexError) as error:
        row.update(result='insufficient_evidence', reason=safe(error))
    return row
