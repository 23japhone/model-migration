"""按客户运行模式为新建服务准备同步观测。"""
from pathlib import Path

from coordination.runtime import sources
from device_contract import pure_tp_command
from migration_contracts import graph_mode

SYNC_FLAG = '--no-async-scheduling'


def observed_options(verification, reference):
    if not reference or 'build' in verification:
        return None
    try:
        observation = sources.bound(reference)
    except sources.ERRORS:
        return None
    docker = verification['service']['docker']
    if (observation.get('image_id') != docker['image_id']
            or observation.get('python') != verification['runtime']['python']):
        return None
    options = observation.get('server_options')
    if isinstance(options, list) and all(isinstance(option, str) for option in options):
        return options
    return None


def mount_capture(service, directory):
    if directory.resolve() != directory:
        raise ValueError('Token 采集根不能经过符号链接')
    mounts = service['docker']['mounts']
    if not any(directory.is_relative_to(Path(item['source'])) for item in mounts):
        mounts.append({'source': str(directory), 'target': str(directory), 'read_only': False})
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)


def normalize_sync_flag(command):
    positions = [i for i, arg in enumerate(command) if arg.replace('_', '-') == SYNC_FLAG]
    if positions:
        command[positions[0]] = SYNC_FLAG
        for index in reversed(positions[1:]):
            del command[index]


def prepare_capture(verification, directory, lookup, adapter='msprobe_pytorch_eager'):
    service = verification['service']
    devices = verification['npu']['devices']
    if service['ownership'] != 'owned' or not devices:
        return '需要自有 NPU 服务'
    command = service['command']
    flags = {arg.partition('=')[0].replace('_', '-') for arg in command}
    if '--async-scheduling' in flags:
        return '显式异步调度与 Token 定向采集冲突'
    if flags & {'--speculative-config', '--no-enforce-eager'} or not pure_tp_command(command, len(devices)):
        return '需要单机纯 TP 的同步 Eager 配置'
    mount_capture(service, directory)
    capture = {'adapter': adapter, 'output_root': str(directory)}
    verification['worker_capture'] = capture
    if SYNC_FLAG in flags:
        normalize_sync_flag(command)
        return '启动命令已指定同步调度'
    supported = lookup()
    if supported is None:
        capture['probe_sync_scheduling'] = True
        return '在最终载体探测同步调度开关'
    if SYNC_FLAG in supported:
        command.append(SYNC_FLAG)
        return '依据镜像 CLI 观察显式指定同步调度'
    return '镜像未提供同步开关，采集前核验实际调度模式'


def attach(session, task, verification, image_observation=None):
    verification['npu']['allocation'] = session.value['steps']['allocation']['receipt']
    accuracy = task.get('accuracy', {})
    baselines = {row['dataset'] for row in accuracy.get('gpu_baselines', [])}
    if accuracy.get('continuous_batching'):
        from .workload import attach_batch
        attach_batch(task, verification, session.parent)
        return
    if graph_mode.requested(task) in graph_mode.MODES:
        directory = session.parent / 'graph-worker-capture'
        mount_capture(verification['service'], directory)
        if verification.get('model', {}).get('quantization') and not baselines:
            verification['worker_capture'] = {'adapter':'msprobe_pytorch_aclgraph', 'output_root':str(directory), 'native_dump':False}
            return
        verification['worker_capture'] = {'adapter': 'msprobe_pytorch_aclgraph', 'output_root': str(directory),
                                          'native_dump': False, 'graph_diagnostic': True,
                                          'graph_diagnostic_bytes': task['environment'].get('graph_diagnostic_bytes', 2 * 1024**3)}
        return
    needs_tokens = any(row['evaluator'] == 'evalscope' and row['name'] in baselines for row in accuracy.get('datasets', []))
    if needs_tokens:
        session.value['token_capture_scheduling'] = prepare_capture(
            verification, session.parent / 'token-worker-capture',
            lambda: observed_options(verification, image_observation))
    if verification.get('model', {}).get('quantization') and 'worker_capture' not in verification:
        session.value['quantization_scheduling'] = prepare_capture(
            verification, session.parent / 'quantization-worker',
            lambda: observed_options(verification, image_observation), adapter='quantization_eager')
