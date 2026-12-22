"""按图参数实际更新或图外卷积调用绑定 host 选择器与设备缓存行。"""
from functools import wraps
from importlib import import_module

from ...decode_cache.hooks import Names, local_call
from ..replay import capturing


def selectors(kw):
    return {'rows':list(kw['cache_indices_opt']),'offsets':list(kw['query_start_loc_opt']),
            'initial':list(kw['initial_state_mode_opt']),'mode':kw['run_mode']}


class Selection:
    def __init__(self,owner,path,kw):
        self.path = path
        self.direct = None if capturing.get() is not None and kw['run_mode']==1 else selectors(kw)
        owner.conv_addresses[kw['conv_state'].data_ptr()] = path

    def verify(self, owner, row, count, initial):
        if self.direct is None:
            matches = owner.conv_updates.get(self.path, [])
            if len(matches)!=1:
                raise ValueError('图内卷积缺少唯一的本轮 host 参数更新')
            route = matches[0]
        else:
            route = self.direct
        frame = getattr(owner, 'frame', {}) or {}
        index = frame.get('batch_row', 0)
        span = frame.get('token_range', [0, count])
        if route['rows'][index:index+1] != [int(row.item())] or route['offsets'][index:index+2] != span:
            raise ValueError('卷积实际 host 行或范围与设备元数据不同')
        if route['mode']==0 and route['initial'][index:index+1] != [int(initial.item())]:
            raise ValueError('卷积实际初始状态模式不同')


def install(owner):
    if hasattr(owner,'conv_addresses'):
        return
    owner.conv_addresses = {}
    module = import_module('vllm_ascend.ops.gdn')
    original = getattr(module,'update_conv1d_graph_params',None)
    if original is None:
        return
    torch = original.__globals__['torch']
    ops = torch.ops._C_ascend
    native = ops.npu_causal_conv1d_custom

    @wraps(native)
    def updated(*args,**kw):
        result = native(*args,**kw)
        if owner.frame is not None:
            path = owner.conv_addresses.get(kw['conv_state'].data_ptr())
            if path:
                owner.conv_updates.setdefault(path,[]).append(selectors(kw))
        return result

    local = Names(torch,ops=Names(torch.ops,_C_ascend=Names(ops,npu_causal_conv1d_custom=updated)))
    module.update_conv1d_graph_params = local_call(original,{'torch':local})
