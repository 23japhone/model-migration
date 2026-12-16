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


def for_task(task, recipe, configured, world_size, quantized=False):
    mode = requested(task)
    batch = task.get('accuracy', {}).get('continuous_batching')
    scheduling = task.get('environment', {}).get('scheduling_mode')
    if scheduling is None and not batch:
        return options(mode, recipe, configured, world_size, quantized)
    asynchronous = scheduling == 'async'
    wanted = 'async_scheduling' if asynchronous else 'no_async_scheduling'
    flags = {k.replace('-', '_'): v for k, v in configured.items()}
    if len(flags) != len(configured):
        raise ValueError('服务配方中存在重复的启动参数')
    for flag in ('async_scheduling', 'no_async_scheduling'):
        if flag in flags and (flag != wanted or flags.pop(flag) is not True):
            raise ValueError('实际部署配方与客户调度模式冲突')
    result = options(mode, recipe, flags, world_size, quantized)
    result.pop('no_async_scheduling', None)
    result[wanted] = True
    if batch:
        if flags.get('enable_prefix_caching') or flags.get('no_enable_prefix_caching', True) is not True or 'speculative_config' in flags:
            raise ValueError('受控混批采集需要冷前缀和常规采样')
        if recipe['max_num_seqs'] < batch['max_in_flight']:
            raise ValueError('本次部署配方 max_num_seqs 小于请求的 max_in_flight')
        result.update(no_enable_prefix_caching=True, max_num_seqs=recipe['max_num_seqs'])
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
