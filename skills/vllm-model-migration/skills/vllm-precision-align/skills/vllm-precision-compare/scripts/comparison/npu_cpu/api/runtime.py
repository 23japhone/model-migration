"""从已保留部署的公开交接和当前设备复核派生 acc_check 载体、挂载及设备索引。"""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from ...evidence import bound, path_of, read
from .. import worker_evidence
from .inputs import digest

sys.path.insert(0, str(Path(__file__).resolve().parents[8] / 'scripts'))
from device_contract import SELECTORS, load as device_evidence
from skill_paths import skill_root


def handoff_for(source):
    report = bound(source).value
    if (report.get('task_id'), report.get('status'), report.get('success')) != ('verify-agent', 'completed', True):
        raise ValueError('L1 执行缺少通过的部署报告')
    raw = bound(report['inputs']['source']).value if report.get('operation') == 'review' else report
    handoff = {'path': raw['evidence']['handoff'], 'sha256': raw['detailed_report']['handoff_sha256']}
    if raw.get('task_id') != 'verify-agent' or report['evidence']['handoff'] != handoff['path']:
        raise ValueError('L1 部署复核与交接来源不符')
    value = bound(handoff).value
    if value['final_service']['state'] != 'retained' or value['model'] != raw['inputs']['model']:
        raise ValueError('L1 部署模型或保留状态不符')
    return handoff, value, report['inputs']['source'] if report.get('operation') == 'review' else source


def inspect(handoff, folder):
    request = {'handoff': handoff}
    path = folder / 'inspect-request.json'
    path.write_text(json.dumps(request), encoding='utf-8')
    output = folder / 'devices'
    cmd = [sys.executable, '-B', str(skill_root('verify-agent') / 'scripts/verify.py'), '--action', 'inspect-devices',
           '--request', str(path), '--work-root', str(output), '--run-id', 'recheck']
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if completed.returncode:
        raise ValueError('执行前未能复核正在运行的服务与设备归属，请查看设备复核回执')
    report = read(json.loads(completed.stdout.strip().splitlines()[-1])['report_path'])
    if (not path_of(report.ref['path']).is_relative_to(output) or report.value['inputs'] != request
            or report.value.get('operation') != 'inspect-devices' or report.value['conclusions'].get('devices') != 'pass'
            or report.value.get('success') is not True or report.value.get('task_id') != 'verify-agent'):
        raise ValueError('实际设备复核回执未通过')
    return report


def devices(topology, mapping):
    rows = mapping['devices']
    physical = [str(row['physical_id']) for row in rows]
    visible = [row['visible_index'] for row in rows]
    if topology != {'tp_size': len(rows), 'devices': physical} or visible != list(range(len(rows))):
        raise ValueError('L1 冻结拓扑与已复核的物理卡或进程索引不一致')
    return visible


def verified_worker(capture, deployment, handoff):
    _, receipt = worker_evidence.verified(capture)
    if receipt['source'] != deployment or receipt['preparation'] != handoff['worker_capture']['receipt']:
        raise ValueError('L1 原始 worker 的部署或采集准备归属不同')


def prepare(diagnostic, capture, folder):
    replay = diagnostic['npu_replay']
    source = replay.get('diagnostic_capture_deployment') or replay.get('native_request', {}).get('measurement', {}).get('deployment')
    if not source:
        raise ValueError('L1 复测缺少绑定的 NPU 部署')
    if capture.get('deployment') != source:
        raise ValueError('L1 采集与冻结部署不一致')
    handoff_ref, handoff, raw_ref = handoff_for(source)
    verified_worker(capture, raw_ref, handoff)
    worker_evidence.reproduction(capture, diagnostic)
    return inspected_context(capture,handoff_ref,handoff,folder)


def inspected_context(capture,handoff_ref,handoff,folder):
    probe = bound(handoff['worker_capture']['receipt']).value['probe']
    declared, mapping, runtime = device_evidence(handoff)
    checked = inspect(handoff_ref, folder)
    observed = checked.value['detailed_report']['device_evidence']
    actual = bound(observed['device_mapping']).value
    for key in ('resource', 'host', 'devices', 'executable_realpath'):
        if mapping[key] != actual[key]:
            raise ValueError('设备复核发现运行载体与原交接不同')
    if bound(observed['effective_runtime']).value['runtime'] != runtime:
        raise ValueError('设备复核发现运行环境变化')
    if (probe['executable_realpath'] != actual['executable_realpath']
            or probe['msprobe_version'] != capture['runtime_versions']['msprobe']):
        raise ValueError('L1 采集探针与已复核解释器或 msProbe 版本不同')
    return {'declared': declared, 'runtime': runtime, 'resource': handoff['resource'], 'python': probe['executable'],
            'physical': capture['topology']['devices'], 'visible': devices(capture['topology'], actual),
            'executable_realpath': actual['executable_realpath'],
            'msprobe_version': capture['runtime_versions']['msprobe'], 'inspection': checked.ref}


def carrier_path(path, kind, declared):
    if kind == 'process':
        return str(path)
    mounts = declared['service']['docker']['mounts']
    matched = [m for m in mounts if path.is_relative_to(m['source'])]
    if len(matched) != 1:
        raise ValueError('采集路径缺少唯一的已验证挂载')
    selected = matched[0]
    dest = Path(selected['target']) / path.relative_to(selected['source'])
    if any(dest.is_relative_to(m['target']) for m in mounts if m is not selected):
        raise ValueError('采集路径被另一容器挂载覆盖')
    return str(dest)


def launch(context, payload):
    runtime = context['runtime']
    python = context['python']
    executable = Path(context['executable_realpath'])
    if not executable.is_absolute() or not Path(python).is_absolute():
        raise ValueError('部署未提供绝对解释器路径')
    if runtime['kind'] == 'process' and Path(python).resolve(strict=True) != executable:
        raise ValueError('部署解释器链接指向已变化')
    code = Path(__file__).with_name('worker.py').read_text(encoding='utf-8')
    env = {k: v for k, v in os.environ.items() if k not in SELECTORS}
    absent = [k for k in SELECTORS if k not in runtime['env']]
    code = 'import os\nfor key in ' + repr(absent) + ': os.environ.pop(key, None)\n' + code
    # 启动已实测的规范二进制，原 venv 路径只用于子解释器的 argv[0]。
    cmd = [str(executable), '-I', '-B', '-c', code]
    if runtime['kind'] == 'docker':
        prefix = ['docker', 'exec', '-i']
        for key, val in runtime['env'].items():
            prefix.extend(['--env', key + '=' + val])
        cmd = [*prefix, context['resource']['identity']['container_id'], *cmd]
    elif runtime['kind'] == 'process':
        env.update(runtime['env'])
    else:
        raise ValueError('L1 需要已绑定的 NPU 载体')
    proc = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True, env=env, timeout=990)
    if proc.returncode:
        raise RuntimeError('目标载体未能执行 acc_check，退出码 ' + str(proc.returncode))
    return json.loads(proc.stdout)


def aten_bindings(row, selected):
    from ..aclgraph.replay import ATEN
    bindings = {}
    for api in row.get('graph_apis', []):
        name = api.get('isolated_name')
        if name not in selected or api.get('operator') not in ATEN:
            continue
        _, op, overload = api['operator'].split('.')
        key = '.'.join(name.split('.')[1:-2])
        dispatch = op + '.' + overload
        if not name.startswith('Aten.') or key not in (op, dispatch) or bindings.get(key, dispatch) != dispatch:
            raise ValueError('独立复算 API 与实测 ATen 重载不一致')
        bindings[key] = dispatch
    return bindings


def execute(context, row, selected, files, folder):
    def mapped(ref):
        return {**ref, 'path': carrier_path(path_of(ref['path']), context['runtime']['kind'], context['declared'])}
    payload = {'apis': list(selected), 'dump': mapped(row['dump_json']), 'files': [mapped(item) for item in files],
               'aten_bindings': aten_bindings(row, selected), 'visible_index': context['visible'][row['rank']],
               'msprobe_version': context['msprobe_version'],
               'executable_realpath': context['executable_realpath'], 'python': context['python']}
    native = launch(context, payload)
    if native['status'] == 'missing_evidence':
        raise ValueError(str(native['reason'])[:1800])
    if native['status'] != 'completed':
        raise RuntimeError(str(native.get('reason', 'acc_check 执行未完成'))[:1800])
    refs = {}
    for kind, prefix in [('summary', 'result'), ('details', 'details')]:
        file = native['csv'][kind]
        if not re.fullmatch('accuracy_checking_' + prefix + r'_[0-9]+\.csv', file['name']):
            raise ValueError('未取得本轮 acc_check 原生 CSV')
        target = folder / file['name']
        with target.open('xb') as stream:
            stream.write(base64.b64decode(file['bytes'], validate=True))
        refs[kind] = {'path': str(target), 'sha256': digest(target)}
    return {**refs, 'device_inspection': context['inspection'], 'visible_index': payload['visible_index'],
            'physical_device': context['physical'][row['rank']], 'aten_dispatcher_bindings': payload['aten_bindings'],
            'msprobe_version': context['msprobe_version'], 'tool': 'msprobe acc_check', 'input_mode': 'real_data',
            'comparison_basis': 'same_inputs_npu_cpu_replay',
            'dump_json': row['dump_json'], 'tensor_inputs': files, 'replayed_apis': list(selected)}
