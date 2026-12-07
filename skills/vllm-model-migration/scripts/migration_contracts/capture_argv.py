"""从部署声明和已准备的采集回执构造载体内的启动 argv。"""
from pathlib import Path


def server_command(request, preparation):
    original = request['service']['command']
    if preparation.get('sync_switch', {}).get('status') == 'supported':
        flags = {arg.replace('_', '-') for arg in original}
        if '--async-scheduling' in flags or not request.get('worker_capture', {}).get('probe_sync_scheduling'):
            raise ValueError('同步调度探测结果与部署声明冲突')
        if '--no-async-scheduling' not in flags:
            return [*original, '--no-async-scheduling']
    return original


def prepared_command(request, preparation):
    original = server_command(request, preparation)
    config_path = preparation['config']['runtime_path']
    bootstrap = str(Path(config_path).parent / 'adapters' / 'bootstrap.py')
    python = request['runtime']['python']
    graph = preparation.get('graph', {})
    if not isinstance(graph, dict):
        raise ValueError('采集准备回执中的 graph 配置无效')
    if graph.get('native'):
        original = [*original, '--additional-config.dump_config_path', config_path]
    if Path(original[0]).name == 'vllm' and original[1:2] == ['serve']:
        return [python, bootstrap, 'cli', *original[1:]]
    index = 1
    while index < len(original) and original[index] in ('-B', '-u'):
        index += 1
    if original[index:index + 2] == ['-m', 'vllm.entrypoints.openai.api_server']:
        return [python, *original[1:index], bootstrap, 'module', *original[index + 2:]]
    return original
