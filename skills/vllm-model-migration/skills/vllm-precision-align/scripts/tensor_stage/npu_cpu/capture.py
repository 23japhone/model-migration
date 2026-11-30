"""定向调用服务所有者，核对独立尝试及其采集和复现回执。"""
from pathlib import Path
import sys

from alignment.evidence import bound, parse, ref, safe, write
from alignment.process import call
from alignment.request import release_skill
from tensor_stage.reproduction import ReplayMismatch


def collect(folder, run_id, diagnostic, level, targets, module_report):
    request = {'schema_version': '1.0', 'diagnostic_request': diagnostic, 'level': level, 'targets': targets}
    if level == 'L1':
        request['l0_report'] = module_report
    path = folder / 'capture.request.json'
    write(path, request)
    work = folder / 'measurements'
    cli = release_skill('verify-agent-plus') / 'scripts/validator.py'
    cmd = [sys.executable, '-B', str(cli), '--action', 'npu-cpu-capture', '--request', str(path),
           '--work-root', str(work), '--run-id', run_id]
    code, stdout = call(cmd, 14400, folder, 'capture')
    if not stdout.strip():
        raise ValueError('采集入口没有返回回执：' + safe((folder / 'capture.stderr.log').read_text()[-500:]))
    summary = parse(stdout)
    path = Path(summary['report_path'])
    if path.resolve() != path or not path.is_relative_to(work / run_id):
        raise ValueError('采集回执不属于本次运行')
    receipt = ref(path)
    measured = bound(receipt)
    if (measured['task_id'], measured['operation'], measured['run_id'], measured['inputs']) != (
            'verify-agent-plus', 'npu-cpu-capture', run_id, request):
        raise ValueError('采集回执与实际请求不同')
    if measured.get('reproduction', {}).get('status') == 'not_reproduced':
        raise ReplayMismatch('NPU 未复现首差所在步的预测', **{**measured['reproduction'], 'receipt': receipt})
    if (code, measured.get('status'), measured.get('success')) != (0, 'completed', True):
        raise ValueError('采集未完成：' + safe(measured.get('diagnostic') or measured.get('uncovered') or receipt))
    return measured['evidence']['capture'], receipt
