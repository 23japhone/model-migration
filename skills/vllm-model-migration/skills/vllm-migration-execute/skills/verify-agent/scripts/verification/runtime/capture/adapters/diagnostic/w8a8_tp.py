"""Recognize standard Dense TP layouts and observe their real process-group calls."""
from contextlib import ExitStack, contextmanager
from functools import partial

from ..alignment.gate import replace


KINDS = {'RowParallelLinear':'row','ColumnParallelLinear':'column','ReplicatedLinear':'replicated',
         'QKVParallelLinear':'qkv','MergedColumnParallelLinear':'merged_column'}
MODULES = {'vllm.model_executor.layers.linear','vllm_ascend.ops.linear'}


def kind_of(module):
    cls = type(module)
    kind = KINDS.get(cls.__name__.removeprefix('Ascend'))
    if cls.__module__ not in MODULES or kind is None or not standard_operation(module, kind):
        raise ValueError('W8A8 多卡模块未使用可核实的标准 Dense TP 实现')
    return kind


def standard_operation(module, kind):
    custom = getattr(module, 'custom_op', None)
    if custom is None:
        return True
    cls = type(custom)
    return kind == 'replicated' and (cls.__module__, cls.__name__) == (
        'vllm_ascend.ops.linear_op', 'CustomReplicatedOp')


def qkv_segments(module):
    head = module.head_size
    v_head = module.v_head_size
    replicas = module.num_kv_head_replicas
    return [[module.total_num_heads*head,1], [module.total_num_kv_heads*head,replicas],
            [module.total_num_kv_heads*v_head,replicas]]


def output_layout(module, kind, rank, size):
    full = module.output_size
    if kind in ('replicated','row'):
        return {'output_size':full, 'output_partition':[[0,full]]}
    if kind in ('qkv','merged_column') and module.gather_output:
        raise ValueError('W8A8 合并投影的 packed all_gather 布局尚未核实')
    widths = module.output_sizes if kind == 'merged_column' else [full]
    segments = qkv_segments(module) if kind == 'qkv' else [[width,1] for width in widths]
    local = module.output_partition_sizes
    if sum(local)*size != full:
        raise ValueError('W8A8 逻辑 N 分片宽度与实际投影不同')
    offset, partition = 0, []
    for (width, replicas), local_width in zip(segments, local, strict=True):
        start = offset + rank//replicas*local_width
        partition.append([start,start+local_width])
        offset += width
    return {'output_size':offset,'output_partition':partition,'output_segments':segments}


def describe(module, rank, size, snap):
    kind = kind_of(module)
    if kind != 'replicated' and (module.tp_rank,module.tp_size) != (rank,size):
        raise ValueError('W8A8 模块 TP 成员与实际 worker 不符')
    start, end = 0, module.input_size
    if kind == 'row':
        start = rank*module.input_size_per_partition
        end = start+module.input_size_per_partition
    return {'format':'w8a8-tp-linear-v1','kind':kind,'rank':rank,'size':size,'input_size':module.input_size,
            'input_partition':[start,end], **output_layout(module, kind, rank, size),
            'input_is_parallel':getattr(module,'input_is_parallel',False),
            'reduce_results':getattr(module,'reduce_results',False),
            'gather_output':getattr(module,'gather_output',False),'skip_bias_add':module.skip_bias_add,
            'return_bias':module.return_bias,'bias':snap.parameter(module.bias) if module.bias is not None else None}


def tp_group():
    from vllm.distributed import get_tp_group
    return get_tp_group()


def operation(tp):
    if tp['kind'] == 'row' and tp['reduce_results']:
        return 'all_reduce'
    return 'all_gather' if tp['gather_output'] else None


@contextmanager
def observe(collector):
    if collector.size == 1:
        yield
        return
    with ExitStack() as hooks:
        try:
            install(collector, hooks)
        except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as error:
            hooks.close()
            yield str(error)
        else:
            yield


def install(collector, hooks):
    group = tp_group()
    members = list(group.ranks)
    if (group.rank_in_group, group.world_size, members) != (collector.rank, collector.size, list(range(collector.size))):
        raise ValueError('W8A8 数值采集需要实际标准纯 TP 通信组')
    for name in ('all_reduce','all_gather'):
        replace(hooks, group, name, wrap(collector, name, getattr(group, name), members))


def wrap(collector, name, original, members):
    def observed(*args, **kwargs):
        if not collector.active:
            return original(*args, **kwargs)
        _, row = collector.active[next(reversed(collector.active))]
        if row.get('issue'):
            return original(*args, **kwargs)
        value = args[0] if args else kwargs.get('input_')
        dim = args[1] if len(args) > 1 else kwargs.get('dim', -1)
        return collector.communication(row, name, partial(original, *args, **kwargs), value, dim, members)
    return observed
