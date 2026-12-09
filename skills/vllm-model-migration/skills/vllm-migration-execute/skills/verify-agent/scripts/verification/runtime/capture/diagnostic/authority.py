"""在公开采集会话 arm 时核对诊断与实际失败调用的来源。"""
from ....evidence import read_bound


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
    if plan.get('w8a8_mode') != diag.get('model', {}).get('w8a8_mode'):
        raise ValueError('worker W8A8 配方与冻结诊断不符')
    if plan.get('w8a8_mode'):
        verify_w8a8_adapters(workers, plan)
    keys = ('case','phase','position','model_identity','prompt_token_ids','prefix_token_ids')
    if any(diag[k] != plan[k] for k in keys):
        raise ValueError('worker 采集范围或实际预测来源不同')
    if plan['level'] == 'L1':
        failed_selection(plan)


def verify_w8a8_adapters(workers, plan):
    required = {'diagnostic/w8a8.py'}
    if len(workers) > 1:
        required.add('diagnostic/w8a8_tp.py')
    if plan.get('original_graph_trace'):
        required.add('aclgraph/diagnostic/quantization/capture.py')
    if any(not required <= worker['adapter_files'].keys() for worker in workers):
        raise ValueError('运行中的 worker 缺少当前拓扑所需的 W8A8 采集适配器')


def failed_selection(plan):
    report = read_bound(plan['l0_report'])
    from migration_contracts.l0_execution import verify as verify_execution
    verify_execution(report, read_bound)
    required = ('vllm-precision-compare','module-cpu','npu-cpu-module-report-v1','mismatch',plan['diagnostic_request'])
    if tuple(report[k] for k in ('task_id','operation','format','result','diagnostic_request')) != required:
        raise ValueError('定向 L1 缺少当前 L0 比较报告')
    l0 = read_bound(report['capture'])
    if l0['level'] != 'L0' or l0['diagnostic_request'] != plan['diagnostic_request']:
        raise ValueError('定向 L1 来源与同一诊断的实测 L0 不同')
    for target in plan['targets']:
        if target not in report['failed_modules'] or not any(all(row.get(k)==v for k,v in target.items()) for row in l0['modules']):
            raise ValueError('目标调用未在实际 L0 报告中失败')
    from migration_contracts.w8a8_tp import peer_targets
    peers = peer_targets(plan['targets'], report, l0) if plan.get('w8a8_mode') else []
    if plan.get('w8a8_peers', []) != peers:
        raise ValueError('L1 W8A8 通信同伴与已验证的 L0 超差调用不符')
