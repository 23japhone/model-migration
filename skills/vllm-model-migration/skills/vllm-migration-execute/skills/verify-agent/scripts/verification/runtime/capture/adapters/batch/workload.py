"""校验显式选择的受控批处理，并在物理前向记录各成员的位置。"""
from .. import state


def validate_request(capture, request):
    if 'continuous_batching' in capture:
        validate(capture['continuous_batching'], request['service']['command'])


def validate(value, command):
    if not isinstance(value, dict) or set(value) != {'max_in_flight', 'scheduling_mode'}:
        raise ValueError('连续批处理需要 max_in_flight 和 scheduling_mode')
    limit = value['max_in_flight']
    if type(limit) is not int or limit < 2 or value['scheduling_mode'] not in ('sync', 'async'):
        raise ValueError('批次并发度或调度模式无效')
    from ...aclgraph.config import option
    flags = {arg.partition('=')[0].replace('_', '-') for arg in command}
    selected = flags & {'--no-async-scheduling', '--async-scheduling'}
    expected = '--async-scheduling' if value['scheduling_mode'] == 'async' else '--no-async-scheduling'
    if selected != {expected} or int(option(command, '--max-num-seqs')) < limit:
        raise ValueError('服务实际命令与受控批处理配置不同')
    if '--no-enable-prefix-caching' not in flags or flags & {'--enable-prefix-caching', '--speculative-config'}:
        raise ValueError('受控批处理需要冷前缀以及普通采样')


def worker_policy(runner):
    import os
    if 'VERIFY_EAGER_ROOT' not in os.environ:
        return {}
    path = state.root() / 'continuous-batch.json'
    if not path.exists():
        return {}
    policy = state.read(path)
    config = runner.vllm_config
    if (runner.use_async_scheduling is not (policy['scheduling_mode'] == 'async') or
            config.scheduler_config.max_num_seqs < policy['max_in_flight'] or config.cache_config.enable_prefix_caching):
        raise ValueError('worker 实际调度、有效批容量或前缀缓存与配置不同')
    return {'continuous_batching': policy}
