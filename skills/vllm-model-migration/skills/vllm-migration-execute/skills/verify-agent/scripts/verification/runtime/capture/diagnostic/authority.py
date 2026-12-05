"""在公开采集会话 arm 时核对诊断与实际失败调用的来源。"""
from ....evidence import read_bound


def incident(source):
    data = read_bound(source)
    policy = {k:v for k,v in data['tensor_tolerances'].items() if k != 'floating_overrides'}
    return {**data,'tensor_tolerances':policy}


def verify(plan, ready):
    workers = ready.get('rank_workers',[ready])
    adapter = 'aclgraph/diagnostic/__init__.py' if plan.get('original_graph_trace') else 'diagnostic/gate.py'
    if any(adapter not in m.get('adapter_files',{}) for m in workers):
        raise ValueError('运行中的 worker 未加载 NPU/CPU 模块采集适配器')
    diag = read_bound(plan['diagnostic_request'])
    if plan.get('original_graph_trace') != diag.get('npu_replay',{}).get('original_graph_trace'):
        raise ValueError('计划与二遍原始图轨迹不同')
    if diag['format'] != 'npu-cpu-diagnostic-request-v1':
        raise ValueError('worker 计划缺少冻结的 NPU/CPU 诊断')
    keys = ('case','phase','position','model_identity','prompt_token_ids','prefix_token_ids')
    if any(diag[k] != plan[k] for k in keys) or diag['prediction_evidence_kind'] != {'gpu':'runtime','npu':'runtime'}:
        raise ValueError('worker 采集范围或实际预测来源不同')
    if plan['level'] == 'L1':
        failed_selection(plan)


def failed_selection(plan):
    report = read_bound(plan['l0_report'])
    required = ('vllm-precision-compare','module-cpu','npu-cpu-module-report-v1','mismatch',plan['diagnostic_request'])
    if tuple(report[k] for k in ('task_id','operation','format','result','diagnostic_request')) != required:
        raise ValueError('定向 L1 缺少当前 L0 比较报告')
    l0 = read_bound(report['capture'])
    if l0['level'] != 'L0' or l0['evidence_kind'] != 'runtime' or incident(l0['diagnostic_request']) != incident(plan['diagnostic_request']):
        raise ValueError('定向 L1 来源与同一诊断的实测 L0 不同')
    for target in plan['targets']:
        if target not in report['failed_modules'] or not any(all(row.get(k)==v for k,v in target.items()) for row in l0['modules']):
            raise ValueError('目标调用未在实际 L0 报告中失败')
