"""客户部署和预检共用的 ACLGraph 启动参数契约。"""
import json

MODES = ('FULL', 'PIECEWISE')


def requested(task):
    return task.get('environment', {}).get('execution_mode', 'eager')


def options(mode, recipe, configured, world_size, quantized=False):
    from .quantization import graph_dtype
    if mode == 'eager':
        return {**configured, 'enforce_eager': True, 'max_num_seqs': recipe['max_num_seqs']}
    if mode not in MODES or not graph_dtype(recipe['dtype'], quantized):
        raise ValueError('客户图采集需要 FULL 或 PIECEWISE 及受支持的计算 dtype')
    normalized = {key.replace('-', '_'): value for key, value in configured.items()}
    if len(normalized) != len(configured):
        raise ValueError('版本配方含重复的启动参数')
    check_graph_options(normalized, world_size)
    config = normalized.pop('compilation_config', {})
    if not isinstance(config, dict) or config.get('cudagraph_mode', mode) != mode:
        raise ValueError('compilation_config 与客户 execution_mode 冲突')
    result = {**normalized, 'compilation_config': {**config, 'cudagraph_mode': mode},
              'no_async_scheduling': True, 'no_enable_prefix_caching': True, 'max_num_seqs': 1}
    if world_size > 1:
        result['distributed_executor_backend'] = 'mp'
    return result


def check_graph_options(options, world_size):
    incompatible = {'async_scheduling', 'speculative_config', 'enable_prefix_caching', 'no_enforce_eager',
                    'cudagraph_mode', 'compilation_config.cudagraph_mode'}
    if options.keys() & incompatible:
        raise ValueError('版本配方与同步、冷前缀图模式冲突')
    for name in ('no_async_scheduling', 'no_enable_prefix_caching'):
        if options.get(name, True) is not True:
            raise ValueError('图模式同步、冷前缀参数必须生效')
    if world_size > 1 and options.get('distributed_executor_backend', 'mp') != 'mp':
        raise ValueError('图模式多卡要求单机 mp 执行器')


def compilation(argv):
    values = []
    for index, arg in enumerate(argv):
        flag, sep, value = arg.partition('=')
        if flag.replace('_', '-') in ('--compilation-config', '-cc'):
            values.append(value if sep else next(iter(argv[index + 1:index + 2]), ''))
    if not values:
        return None
    if len(values) != 1:
        raise ValueError('重复的 compilation_config')
    config = json.loads(values[0])
    if type(config) is int:
        return None  # vLLM 允许只指定编译级别，此形式没有指定图模式。
    if not isinstance(config, dict):
        raise ValueError('compilation_config 必须是对象')
    return config


def declared(argv):
    return (compilation(argv) or {}).get('cudagraph_mode')


def verification_keys(report, standard):
    from .quantized_receipt import original, required
    if required(original(report)):
        standard = standard | {'quantization'}
    graph_requested = report['inputs'].get('worker_capture', {}).get('adapter') == 'msprobe_pytorch_aclgraph'
    if graph_requested or report.get('operation') == 'review' and 'graph_execution' in report['conclusions']:
        return standard | {'graph_execution'}
    return standard
