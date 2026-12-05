"""以独立的真实 NPU Token 回执授权原图组件验收及同实例重放。"""
import hashlib
import json
from pathlib import Path

from ....evidence import read_bound, sha256


def identity(plan):
    if 'component_probe' in plan:
        return {'format':'npu-graph-component-capture-v1','component_probe':plan['component_probe']}
    return {'format':'npu-cpu-worker-capture-v1','diagnostic_request':plan['diagnostic_request']}


def context(receipt_ref, deployment, position):
    receipt = read_bound(receipt_ref)
    sample = read_bound(receipt['token_sample'])
    if receipt['profile'] != 'token_prediction' or receipt['source'] != deployment or sample['evidence_kind'] != 'runtime':
        raise ValueError('组件计划需要同部署的真实 Token 采集回执')
    tokens = sample['output_token_ids']
    if (receipt['sample_key'] != sample['sample_id'] or receipt['graph_trace'] != sample['graph_trace']
            or type(position) != int or not 1 <= position <= len(tokens)):
        raise ValueError('原请求的图、题目或目标接受步不符')
    prompt = sample['prompt_token_ids']
    return {'case':{'subset':'npu-graph-component','sample_id':sample['sample_id']},'position':position,
            'prompt_token_ids':prompt,'prefix_token_ids':prompt+tokens[:position-1],
            'phase':'prefill' if position==1 else 'decode','original_graph_trace':sample['graph_trace']}


def model_id(source):
    deployment = read_bound(source)
    handoff = read_bound({'path':deployment['evidence']['handoff'],'sha256':deployment['detailed_report']['handoff_sha256']})
    files = handoff['model']['files']
    if not handoff['model']['weight_files'] or not set(handoff['model']['weight_files'])<=files.keys():
        raise ValueError('实测部署未交接已绑定的模型权重')
    return hashlib.sha256(json.dumps(files,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def check_trigger(ref, receipt, position):
    report = read_bound(ref)
    state = tuple(report[k] for k in ('task_id','operation','validity','result','first_anomalous_token','sample_id'))
    if state!=('vllm-precision-compare','token','valid','mismatch',position,receipt['sample_key']):
        raise ValueError('独立组件未使用实际双端比较签发的首差')
    evidence = report['evidence']
    inputs = read_bound(evidence['request'])
    if (report['evidence_kind']!={'npu':'runtime','gpu':'runtime'} or evidence['npu']!=receipt['token_sample']
            or any(inputs[k]!=evidence[k] for k in ('gpu','npu')) or inputs['case']['sample_id']!=receipt['sample_key']):
        raise ValueError('首差证据没有绑定原请求的预测实物')


def verify(plan, request, ready):
    from .graph import verify_workers
    verify_workers(ready)
    probe = plan['component_probe']
    if probe['format'] != 'npu-graph-component-probe-v1' or 'diagnostic_request' in plan:
        raise ValueError('独立设备验收范围与客户诊断冲突')
    source = read_bound(request['source'])['source']
    expected = context(probe['original_receipt'],source,plan['position'])
    if model_id(source) != plan['model_identity'] or any(expected[k]!=plan[k] for k in expected):
        raise ValueError('组件计划与原始图请求或模型不同')
    if 'token_comparison' in probe:
        check_trigger(probe['token_comparison'],read_bound(probe['original_receipt']),plan['position'])
    if plan['level']=='L1':
        failed_selection(plan)


def failed_selection(plan):
    report = read_bound(plan['l0_report'])
    l0 = read_bound(report['capture'])
    if (report['format']!='npu-graph-component-module-report-v1' or l0['format']!='npu-graph-component-capture-v1'
            or l0['component_probe']!=plan['component_probe'] or l0['position']!=plan['position'] or l0['level']!='L0'
            or l0['reproduction']['relation']!='same_graph_instances'):
        raise ValueError('组件 L1 未绑定同次设备验收的实际 L0')
    for target in plan['targets']:
        check_target(target,report,l0)


def check_target(target,report,l0):
    def matches(row):
        return all(row.get(k)==v for k,v in target.items())
    actual = [row for row in l0['modules'] if matches(row)]
    compared = [row for row in report['modules'] if matches(row)]
    if (target not in report['failed_modules'] or len(actual)!=1 or len(compared)!=1
            or compared[0].get('result')!='fail' or compared[0]['forward_id']!=actual[0]['forward_id']):
        raise ValueError('组件 L1 目标未在该前向的 CPU 比较中超出容差')


def reproduction(plan, prediction, trace):
    from migration_contracts.graph_equivalence import compare
    receipt = read_bound(plan['component_probe']['original_receipt'])
    sample = read_bound(receipt['token_sample'])
    graph = compare(read_bound(receipt['graph_trace']),read_bound(trace),plan['position'],True,read_bound)
    index = plan['position']-1
    if sample['output_token_ids'][index]!=prediction['token_id']:
        raise ValueError('原请求与目标采集的实际接受 Token 不同')
    for field in ('raw_logits','processed_probs'):
        prior,actual = sample[field][index],prediction[field]
        path = Path(receipt['token_sample']['path']).parent / prior['path']
        if sha256(path)!=prior['sha256'] or any(prior[k]!=actual[k] for k in ('size','dtype','sha256')):
            raise ValueError('原请求与目标采集的全词表向量不同：'+field)
    return {**graph,'vectors':'identical','original':receipt['graph_trace'],'observed':trace}
