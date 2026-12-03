"""只从实际写算子的物理目标视图采样；不使用 L0 页表推算写槽。"""
from contextlib import ExitStack
from functools import wraps
import hashlib

from ..decode_cache.hooks import Names, bind_method
from ..decode_cache.snapshots import fence, observer_only
from ..diagnostic.qwen3.descriptors import ATTENTION
from ..diagnostic.reference import type_name
from ..diagnostic.snapshots import Snapshots


def slot_views(buffer, slots, heads_first):
    if buffer.ndim != 4 or type(heads_first) is not bool:
        raise ValueError('不支持的分页缓存布局')
    pages = buffer.transpose(1, 2) if heads_first else buffer
    page = pages.shape[1]
    if len(set(slots)) != len(slots) or any(type(i) is not int or not 0 <= i < len(pages)*page for i in slots):
        raise ValueError('写算子槽位重复或超出缓存池')
    return [pages[i//page, i%page] for i in slots]


def before_write(args, positions, watchpoint):
    slots = args['slot_mapping'].reshape(-1).tolist()
    if not positions or len(slots) != len(positions):
        raise ValueError('实际写入槽数量与本次有效位置不同')
    handles = {}
    for key in ('key', 'value'):
        buffer = args[key+'_cache']
        fence(buffer)
        views = slot_views(buffer, slots, args['use_bnsd'])
        watch = watchpoint()
        initial = [watch.watch(str(i), view).digest for i, view in enumerate(views)]
        handles[key] = (views, watch, initial)
    return slots, handles


def after_write(handles, snapshots):
    import torch
    result = {}
    for key, (views, watch, initial) in handles.items():
        fence(views[0])
        changes = watch.check(op_name='reshape_and_cache', active_streams=None)
        if changes['rebound'] or any(change.get('rebound') for change in changes['changes']):
            raise ValueError('MindIE 观察到物理缓存视图重绑')
        observed = list(initial)
        for change in changes['changes']:
            observed[int(change['name'])] = change['digest_after']
        # 逐行拷回校验，包含算子写入相同数值的情况。
        cpu = torch.stack(views).detach().to('cpu').contiguous()
        for row, digest in zip(cpu, observed, strict=True):
            if hashlib.sha256(row.view(torch.uint8).numpy().tobytes()).hexdigest() != digest:
                raise ValueError('写后数据与 MindIE 观察摘要不同')
        result[key] = snapshots.tensor(cpu, True)
    return result


class WriteObserver:
    def __init__(self, rec):
        self.frame = rec.frame
        self.frame['attention_writes'] = []
        self.frame['attention_write_errors'] = []
        folder = rec.folder / ('writes-' + self.frame['forward_id'])
        folder.mkdir()
        self.snapshots = Snapshots(folder)

    def error(self, layer, error):
        self.frame['attention_write_errors'].append({'layer': layer, 'reason': str(error)})

    def wrap(self, original, layer, watchpoint):
        @wraps(original)
        def written(*args, **kwargs):
            handles = None
            try:
                with observer_only():
                    slots, handles = before_write(kwargs, self.frame['positions'], watchpoint)
            except (ValueError, KeyError, TypeError, RuntimeError, OSError, AttributeError) as error:
                self.error(layer, error)
            result = original(*args, **kwargs)
            if handles:
                try:
                    with observer_only():
                        values = after_write(handles, self.snapshots)
                    self.frame['attention_writes'].append({'layer': layer, 'positions': self.frame['positions'],
                                                          'slots': slots, **values})
                except (ValueError, KeyError, TypeError, RuntimeError, OSError, AttributeError) as error:
                    self.error(layer, error)
            return result
        return written

    def install(self, stack, model, watchpoint):
        for path, module in model.named_modules():
            if type_name(module) != ATTENTION:
                continue
            hits = 0
            for name in ('reshape_and_cache', 'do_kv_cache_update'):
                method = getattr(module.impl, name, None)
                device = getattr(method, '__globals__', {}).get('DeviceOperator')
                if device is not None:
                    wrapped = self.wrap(device.reshape_and_cache, path, watchpoint)
                    bind_method(stack, module.impl, name, 'DeviceOperator', Names(device, reshape_and_cache=wrapped))
                    hits += 1
            if not hits:
                self.error(path, '后端缺少受支持的写缓存挂点')


def begin(rec):
    from importlib.metadata import PackageNotFoundError, version
    import torch
    observer = WriteObserver(rec)
    versions = {}
    for package in ('torch-npu','vllm-ascend','mindie-debugger'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    rec.frame['attention_platform'] = {**versions, 'cann':getattr(torch.version, 'cann', None)}
    hooks = ExitStack()
    try:
        rec.frame['attention_platform']['device_name'] = torch.npu.get_device_name()
        from mindie_debugger.precision import MemoryWatchpoint
        observer.install(hooks, rec.runner.get_model(), MemoryWatchpoint)
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, OSError) as error:
        hooks.close()
        observer.error('*', error)
    rec.attention_write_hooks = hooks
