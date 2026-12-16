"""通过独立解释器执行配置探测和原生 run_task。"""
from pathlib import Path

from ...evidence import load, write
from ..capture import recording
from ..process import execute as run_process
from .completion import validate_response
from .jobs import native_job, probe_job


def prepare(request, inputs, attempt):
    payload = attempt / 'probe-request.json'
    write(payload, {'request': request, 'handoff': inputs['handoff'], 'asset': inputs['asset'],
                    'identity': inputs['identity'], 'service_snapshot': inputs['service_snapshot'],
                    'attempt': str(attempt), 'batch_policy': inputs.get('deployment_raw', {}).get('inputs', {}).get('worker_capture', {}).get('continuous_batching')})
    output = attempt / 'config-index.json'
    argv = [request['evaluator']['python'], '-I', '-B', str(Path(__file__).with_name('entry.py')),
            'probe', str(payload), str(output)]
    with probe_job(request, argv, inputs, attempt) as command:
        run_process(command, attempt / 'configuration', 60)
    return load(output)


def execute(request, task, attempt):
    root = Path(task['output_root']); root.mkdir(parents=True, exist_ok=False)
    timeout = request['evaluator'].get('timeout_seconds', 14400)
    with recording(task['endpoint'], root / 'http-capture', min(timeout, 3600), validate_response) as endpoint:
        config = load(task['config'])
        config.update(api_url=endpoint + '/v1', work_dir=str(root / 'evalscope'), no_timestamp=True)
        path = root / 'execution.json'; write(path, config)
        argv = [request['evaluator']['python'], '-I', '-B', str(Path(__file__).with_name('entry.py')), 'run', str(path)]
        if 'graph_scope' in task or 'batch_scope' in task:
            argv.append('graph')
        with native_job(request, argv, path, root / 'evalscope', attempt / 'dataset-cache') as command:
            process = run_process(command, attempt / ('process-' + task['dataset']), timeout, check=False)
    if 'graph_scope' in task:
        from .graph import archive
        task['graph_report'] = archive(task)
    if 'batch_scope' in task:
        from .workload import archive
        task['batch_report'] = archive(task)
    return process
