"""L0 比较、阶段、客户汇总和 L1 采集共同核对的本次执行证据。"""

import re


def measurement(request, read, receipt, attempt):
    if not isinstance(attempt, str) or not re.fullmatch('[a-f0-9]{64}', attempt):
        raise ValueError('缺少本次 L0 尝试标识')
    measured = read(receipt)
    expected = ('verify-agent-plus', 'npu-cpu-capture', 'completed', True)
    if tuple(measured.get(k) for k in ('task_id', 'operation', 'status', 'success')) != expected:
        raise ValueError('L0 缺少本轮成功的采集回执')
    inputs = measured['inputs']
    if (inputs.get('attempt_id'), inputs['diagnostic_request'], inputs['level'], inputs['targets'],
            measured['evidence']['capture']) != (attempt, request['diagnostic_request'], 'L0', [], request['capture']):
        raise ValueError('L0 采集未绑定本次尝试、诊断或张量包')
    capture = read(request['capture'])
    evidence = measured['evidence']
    if (any(evidence[k] != capture[k] for k in ('source_receipt', 'worker_capture')) or
            measured['reproduction'] != capture['reproduction'] or capture['reproduction']['status'] != 'reproduced'):
        raise ValueError('L0 测量回执未绑定实际 worker 和复现结果')
    upstream = read(capture['source_receipt'])
    plan = read(upstream['plan'])
    if (plan.get('attempt_id'), upstream['tensor_bundle'], upstream['trace_id'], capture['diagnostic_request']) != (
            attempt, capture['worker_capture'], capture['trace_id'], request['diagnostic_request']):
        raise ValueError('L0 工作进程的采集计划、前向或张量包不属于本次尝试')
    return measured


def verify(report, read, receipt=None):
    execution = report.get('execution', {})
    if (execution.get('kind'), execution.get('device')) != ('docker', 'cpu') or not execution.get('torch_version'):
        raise ValueError('L0 报告缺少容器内 CPU 复算证据')
    source = execution['capture_receipt']
    if receipt is not None and source != receipt:
        raise ValueError('L0 报告引用了其他采集尝试')
    measurement(report, read, source, execution['attempt_id'])
    capture = read(report['capture'])
    if any(not capture.get(k) or capture[k] != execution[k] for k in ('trace_id', 'forward_id')):
        raise ValueError('L0 CPU 结果与本次 NPU 前向不同')
    replay = read(report['diagnostic_request'])['npu_replay']
    expected = replay.get('diagnostic_capture_deployment') or replay['native_request']['measurement']['deployment']
    if capture['deployment'] != expected or execution['torch_version'] != capture['runtime_versions']['torch']:
        raise ValueError('CPU 复算的部署或 PyTorch 版本与采集不同')
    deployment = read(capture['deployment'])
    if deployment.get('operation') == 'review':
        deployment = read(deployment['inputs']['source'])
    handoff = read({'path': deployment['evidence']['handoff'], 'sha256': deployment['detailed_report']['handoff_sha256']})
    probe = read(handoff['worker_capture']['receipt'])['probe']
    if (handoff['resource']['kind'], handoff['resource']['identity']) != ('docker', execution['identity']):
        raise ValueError('L0 CPU 作业与原采集容器不同')
    if (probe['executable'], probe['executable_realpath']) != (execution['python'], execution['executable_realpath']):
        raise ValueError('L0 CPU 作业与采集解释器不同')
    return execution
