"""NPU 图采集部署参数。模式在编图之前确定。"""
import json

ADAPTER = 'msprobe_pytorch_aclgraph'


def option(command, name):
    values = []
    for i, arg in enumerate(command):
        key, equal, value = arg.partition('=')
        if key.replace('_', '-') == name:
            values.append(value if equal else next(iter(command[i+1:i+2]), ''))
    if len(values) != 1:
        raise ValueError('需要唯一的服务参数 ' + name)
    return values[0]


def settings(request):
    from migration_contracts.quantization import graph_dtype
    command = request['service']['command']
    flags = {arg.split('=')[0].replace('_', '-') for arg in command}
    batch = request['worker_capture'].get('continuous_batching')
    if batch:
        from ..adapters.batch.workload import validate
        validate(batch, command)
    required = {'--no-enable-prefix-caching'} if batch else {'--no-async-scheduling', '--no-enable-prefix-caching'}
    if ('--enforce-eager' in flags or not required <= flags
            or flags & {'--enable-prefix-caching', '--speculative-config'} or (not batch and '--async-scheduling' in flags)
            or (not batch and option(command, '--max-num-seqs') != '1') or not graph_dtype(option(command, '--dtype'), request.get('model', {}).get('quantization'))):
        raise ValueError('ACLGraph 采集要求受支持的计算 dtype、同步调度、单请求和冷前缀')
    config = json.loads(option(command, '--compilation-config'))
    if not isinstance(config, dict) or config.get('cudagraph_mode') not in ('FULL', 'PIECEWISE'):
        raise ValueError('ACLGraph 需要明确的 FULL 或 PIECEWISE')
    return observation(request, config['cudagraph_mode'])


def observation(request, mode):
    capture = request['worker_capture']
    observer = 'decode_cache' in capture
    if observer and capture['decode_cache'].get('layer_scope', 'all') != 'all':
        raise ValueError('图模式需要全层观察')
    native = capture.get('native_dump', True)
    if type(native) != bool or observer and not native:
        raise ValueError('图缓存观测须与原生 msProbe 联合部署')
    diagnostic = capture.get('graph_diagnostic', False)
    if type(diagnostic) is not bool:
        raise ValueError('graph_diagnostic 须为布尔值')
    if len(request['npu']['devices']) > 1 and observer:
        raise ValueError('图缓存全层快照仅支持单卡')
    options = {'graph_diagnostic': True} if diagnostic else {}
    if 'graph_diagnostic_bytes' in capture:
        budget = capture['graph_diagnostic_bytes']
        if not diagnostic or type(budget) is not int or budget < 1:
            raise ValueError('图诊断预算需要启用 graph_diagnostic 且为正整数')
        options['graph_diagnostic_bytes'] = budget
    return {**options, 'requested_mode': mode, 'native': native, 'observe_cache': observer}


def native_config(path):
    return {'task': 'tensor', 'level': 'mix', 'rank': [], 'dump_path': str(path),
            'dump_enable': False, 'tensor': {'list': []}}


def check_collection(request, ready):
    if 'rank_workers' in ready:
        raise ValueError('多卡图会话需要显式选择 token_prediction 或定点诊断')
    if ('cache_capture' in request) != ready['graph']['observe_cache'] or 'cache_output_index' in request:
        raise ValueError('图采集的全程观测范围须匹配捕图时的配置')
