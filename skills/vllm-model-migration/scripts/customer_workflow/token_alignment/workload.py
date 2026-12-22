"""为三层复用同一次受控负载的服务观察目录和调度参数。"""
from migration_contracts import graph_mode
from .deployment import mount_capture


def attach_batch(task, verification, parent):
    directory = parent / 'batch-worker-capture'
    mount_capture(verification['service'], directory)
    batch = {**task['accuracy']['continuous_batching'], 'scheduling_mode': task['environment']['scheduling_mode']}
    capture = {'output_root': str(directory), 'continuous_batching': batch, 'adapter': 'msprobe_pytorch_eager'}
    if graph_mode.requested(task) in graph_mode.MODES:
        capture.update(adapter='msprobe_pytorch_aclgraph', native_dump=False, graph_diagnostic=True,
                       graph_diagnostic_bytes=task['environment'].get('graph_diagnostic_bytes', 2 * 1024**3))
    verification['worker_capture'] = capture
