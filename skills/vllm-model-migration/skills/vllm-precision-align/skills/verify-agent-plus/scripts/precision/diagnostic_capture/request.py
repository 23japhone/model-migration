"""核对冻结的题目、部署、真实预测与已超限的 L0 调用。"""
import re

from .. import contract
from ..evidence import bound
from ..quality.contract import run_request
from ..token_run.run import checked_rows, replay_measurement


def validate(request):
    required = ('schema_version','diagnostic_request','level','targets')
    level = request.get('level')
    contract.object_fields(request, (*required,'l0_report') if level == 'L1' else required)
    if request['schema_version'] != '1.0' or level not in ('L0','L1'):
        raise ValueError('无效的 NPU/CPU 采集请求版本或层级')
    contract.reference(request['diagnostic_request'])
    targets = request['targets']
    if not isinstance(targets,list) or bool(targets) != (level == 'L1'):
        raise ValueError('L0 应提供空清单，L1 需要失败模块调用清单')
    if level == 'L1':
        contract.reference(request['l0_report'])
        keys = [target_key(t) for t in targets]
        if len(set(keys)) != len(keys):
            raise ValueError('同一 L1 调用重复')


def target_key(item):
    contract.object_fields(item,('module_path','rank','occurrence','input_sha256'))
    if not isinstance(item['module_path'],str) or not item['module_path']:
        raise ValueError('L1 目标模块为空')
    if any(type(item[k]) is not int or item[k] < 0 for k in ('rank','occurrence')):
        raise ValueError('L1 目标 rank 或调用序号无效')
    if not isinstance(item['input_sha256'], str) or not re.fullmatch('[0-9a-f]{64}',item['input_sha256']):
        raise ValueError('L1 输入摘要无效')
    return item['rank'],item['module_path'],item['occurrence']


def incident(reference):
    value = bound(reference)
    policy = dict(value['tensor_tolerances'])
    policy.pop('floating_overrides',None)
    return {**value,'tensor_tolerances':policy}


def authorize_targets(request):
    if request['level'] != 'L1':
        return
    report = bound(request['l0_report'])
    expected = ('npu-cpu-module-report-v1','vllm-precision-compare','module-cpu','mismatch',request['diagnostic_request'])
    if tuple(report[k] for k in ('format','task_id','operation','result','diagnostic_request')) != expected:
        raise ValueError('L1 缺少同一诊断的失败 L0 比较回执')
    l0 = bound(report['capture'])
    if (l0['level'],l0['evidence_kind']) != ('L0','runtime') or incident(l0['diagnostic_request']) != incident(request['diagnostic_request']):
        raise ValueError('失败模块回执与实测 L0 采集不同')
    for target in request['targets']:
        matches = [r for r in l0['modules'] if all(r.get(k) == v for k,v in target.items())]
        if len(matches) != 1 or target not in report['failed_modules']:
            raise ValueError('L1 只接受已实测且 L0 超差的相同 rank、模块调用和输入')


def check_trigger(diag):
    token = bound(diag['token_report'])
    case = diag['case']
    row, = [r for r in token['cases'] if all(r.get(k)==v for k,v in case.items())]
    if (token['quality_report'],token['selection'],row['comparison'],row['result'],row['first_anomalous_token']) != (
            diag['quality_report'],diag['selection'],diag['comparison'],'mismatch',diag['position']):
        raise ValueError('诊断请求和二遍异常记录不同')
    comparison = bound(diag['comparison'])
    source = bound(comparison['evidence']['request'])
    if comparison['first_anomalous_token'] != diag['position'] or (comparison['subset'],comparison['sample_id']) != (case['subset'],case['sample_id']):
        raise ValueError('两遍比较回执未绑定该题目的首差步')
    if (source['case'],source['token_alignment'],comparison['result'],comparison['validity']) != (
            case,diag['token_alignment'],'mismatch','valid'):
        raise ValueError('首差题目、容差或比较回执无效')
    for side, ref in diag['predictions'].items():
        if (source[side],comparison['evidence'][side]) != (ref,ref):
            raise ValueError('首差预测源不同')
        record = bound(ref)
        if row['evidence_kind'].get(side) != 'runtime' or record.get('evidence_kind',row['evidence_kind'][side]) != 'runtime':
            raise ValueError('模拟预测不能触发实际 NPU 模型诊断')
        if (record['sample_id'] != case['sample_id'] or record['prompt_token_ids'] != diag['prompt_token_ids']
                or record['prompt_token_ids'] + record['output_token_ids'][:diag['position']-1] != diag['prefix_token_ids']):
            raise ValueError('原始预测题号、输入或目标前文不同')


def inputs(request):
    diag = bound(request['diagnostic_request'])
    if diag.get('format') != 'npu-cpu-diagnostic-request-v1' or set(diag['predictions']) != {'npu','gpu'}:
        raise ValueError('缺少已冻结的 NPU/CPU 诊断请求')
    authorize_targets(request)
    check_trigger(diag)
    replay = diag['npu_replay']
    native = run_request(replay['native_request'])
    quality = bound(diag['quality_report'])
    if (replay['prediction'],replay['quality_measurement'],native['protocol'],diag['model']['deployment']) != (
            diag['predictions']['npu'],quality['evidence']['measurement'],diag['protocol'],native['measurement']['deployment']):
        raise ValueError('重放的模型、部署、来源或协议不同')
    selected = bound(diag['selection'])
    case, = [row for row in selected['cases'] if all(row[k]==v for k,v in diag['case'].items())]
    checked_rows([case], [s for s in quality['scores'] if s['precision_target']=='fail'])
    if selected['quality_report'] != diag['quality_report'] or selected['dataset'] != native['protocol']['dataset']:
        raise ValueError('选题清单不属于该质量报告')
    first = replay_measurement(quality,{'native_request':native},[case])
    alternate = replay.get('diagnostic_capture_deployment')
    if alternate:
        from .graph import deployment
        native = deployment(native,alternate)
    return diag,native,case,first


def worker_plan(request, diagnostic, observed, before):
    from ..runtime.tp_topology import observed as topology_of
    record = bound(diagnostic['predictions']['npu'])
    topology = topology_of(before,observed['identity']['server_command'])
    expected = [diagnostic['npu_replay'].get('topology'),record.get('topology')]
    if not topology or any(t != topology for t in expected if t is not None):
        raise ValueError('当前单机纯 TP 设备映射与冻结的部署或预测不符')
    devices = topology['devices']
    prep = bound(observed['handoff']['worker_capture']['receipt'])
    versions = observed['handoff']['runtime']['versions']
    frozen = {**{k:versions[k] for k in ('torch','vllm') if k in versions}, 'msprobe':prep['probe']['msprobe_version']}
    if 'observed_inventory' in record:
        actual = bound(record['observed_inventory'])['versions']
        if any(actual.get(k) != v for k,v in frozen.items()):
            raise ValueError('部署与二遍 worker 的实际软件版本不同')
        frozen = actual
    common = {}
    if record.get('graph_trace'):
        common['original_graph_trace'] = record['graph_trace']
    if common.get('original_graph_trace') != diagnostic['npu_replay'].get('original_graph_trace'):
        raise ValueError('冻结请求与原始图预测来源不一致')
    common.update({k:diagnostic[k] for k in ('case','position','phase','prompt_token_ids','prefix_token_ids','model_identity')})
    return {**common, 'format':'npu-cpu-worker-plan-v1','level':request['level'],'targets':request['targets'],
            'diagnostic_request':request['diagnostic_request'],'runtime_versions':{'npu':frozen},
            **({'l0_report':request['l0_report']} if 'l0_report' in request else {}),
            'capture_mode':{'world_size':len(devices)}, 'topology':{'npu':topology},
            **({'ranks':list(range(len(devices)))} if len(devices)>1 else {'rank':0})}
