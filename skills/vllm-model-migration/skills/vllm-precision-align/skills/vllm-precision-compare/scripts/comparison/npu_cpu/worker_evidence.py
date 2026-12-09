"""复核公开采集包对应的 worker、租约和目标预测复现回执。"""
from ..evidence import bound


def verified(capture):
    worker = bound(capture['worker_capture']).value
    keys = ('level', 'diagnostic_request', 'targets', 'case', 'position', 'phase', 'forward_id', 'prefix_token_ids',
            'model_identity', 'modules', 'uncovered', 'topology', 'runtime_versions', 'trace_id')
    if worker['format'] != 'npu-cpu-worker-capture-v1' or any(worker[k] != capture[k] for k in keys):
        raise ValueError('采集包的调用或现场与原始 worker 不同')
    if worker.get('graph_trace') != capture.get('graph_trace'):
        raise ValueError('图轨迹没有绑定原始 worker')
    if worker.get('prediction') != capture.get('prediction'):
        raise ValueError('目标预测未绑定实际 worker')
    if worker.get('w8a8_mode') != capture.get('w8a8_mode'):
        raise ValueError('W8A8 配方未绑定实际 worker')
    receipt = bound(capture['source_receipt']).value
    expected = {'tensor_bundle': capture['worker_capture'], 'trace_id': worker['trace_id'],
                'sample_key': capture['case']['sample_id']}
    if any(receipt[k] != v for k, v in expected.items()):
        raise ValueError('原始采集租约与 worker 或题目不同')
    plan = bound(receipt['plan']).value
    if any(plan[k] != capture[k] for k in ('level', 'diagnostic_request', 'targets', 'case', 'position')):
        raise ValueError('采集计划未绑定原始工作进程的目标调用')
    if plan.get('w8a8_mode') != capture.get('w8a8_mode'):
        raise ValueError('W8A8 配方未绑定原采集计划')
    reproduction = capture['reproduction']
    if (reproduction['status'], reproduction['capture']) != ('reproduced', capture['worker_capture']):
        raise ValueError('目标预测复现回执未绑定原始 worker')
    return worker, receipt


def vector_id(value):
    if isinstance(value, list):
        return value
    # 原件会复制到独立的复现比较目录，按摘要、元素数及精度核对同一份实际值。
    return {k: value[k] for k in ('sha256', 'size', 'dtype')}


def target(source, expected, diagnostic):
    row = bound(source).value
    if any(row.get(k) != v for k, v in diagnostic['case'].items()):
        raise ValueError('目标预测比较使用了不同样本')
    if row['prompt_token_ids'] != diagnostic['prefix_token_ids'] or row['output_token_ids'] != [expected['token_id']]:
        raise ValueError('复现比较使用了不同前文或目标 Token')
    for name in ('raw_logits', 'processed_probs'):
        vector, = row[name]
        if vector_id(vector) != vector_id(expected[name]):
            raise ValueError('复现比较使用了不同的目标预测向量')


def reproduction(capture, diagnostic):
    proof = capture['reproduction']
    original = diagnostic['predictions']['npu']
    position = diagnostic['position']
    if (proof['original'], proof['position']) != (original, position):
        raise ValueError('复现证据与首差来源或输出序号不一致')
    report = bound(proof['comparison']).value
    if tuple(report.get(k) for k in ('task_id','operation','status','validity','result')) != (
            'vllm-precision-compare', 'token', 'completed', 'valid', 'aligned'):
        raise ValueError('目标步缺少已核实的 NPU 预测复现比较')
    request = bound(report['evidence']['request']).value
    if (request['case'], request['token_alignment']) != (diagnostic['case'], diagnostic['token_alignment']):
        raise ValueError('预测复现比较与诊断请求的样本或容差不同')
    if any(request[k] != report['evidence'][k] for k in ('gpu', 'npu')):
        raise ValueError('预测复现报告未绑定实际输入')
    if 'original_graph_trace' in diagnostic['npu_replay'] or 'graph_trace' in capture:
        from .aclgraph.proof import check
        check(capture,diagnostic)
    first = bound(original).value
    if first['prompt_token_ids'] + first['output_token_ids'][:position-1] != diagnostic['prefix_token_ids']:
        raise ValueError('首轮预测记录与待复现目标步的前文不同')
    expected = {k: first[k][position - 1] for k in ('raw_logits','processed_probs')}
    target(request['gpu'], {**expected, 'token_id': first['output_token_ids'][position - 1]}, diagnostic)
    target(request['npu'], capture['prediction'], diagnostic)
