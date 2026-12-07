"""从已加载的注意力实例检查写侧依赖及其实际挂点。"""
from ..diagnostic.qwen3.descriptors import ATTENTION
from ..diagnostic.reference import type_name


def writers(impl):
    for name in ('reshape_and_cache', 'do_kv_cache_update'):
        method = getattr(impl, name, None)
        device = getattr(method, '__globals__', {}).get('DeviceOperator')
        if callable(getattr(device, 'reshape_and_cache', None)):
            yield name, device


def watchpoint_type():
    from mindie_debugger.precision import MemoryWatchpoint
    if not all(callable(getattr(MemoryWatchpoint, key, None)) for key in ('watch', 'check')):
        raise ValueError('MemoryWatchpoint 缺少 watch/check 接口')
    return MemoryWatchpoint


def capability(model):
    try:
        layers = {path: module for path, module in model.named_modules() if type_name(module) == ATTENTION}
        required = {f'model.layers.{i}.self_attn.attn' for i in range(40)}
        if layers.keys() != required:
            raise ValueError('需要 Qwen3-14B 的 40 个 attention 层')
        watchpoint_type()
        hooks = {path: [name for name, _ in writers(module.impl)] for path, module in layers.items()}
        missing = [path for path, names in hooks.items() if not names]
        if missing:
            raise ValueError('后端缺少支持的 KV 写挂点：' + ', '.join(missing))
        return {'status': 'ready', 'hooks': hooks}
    except Exception as error:
        # 此能力是可选诊断。其他采集任务仍需自己的就绪回执。
        return {'status': 'unavailable', 'reason': str(error)}
