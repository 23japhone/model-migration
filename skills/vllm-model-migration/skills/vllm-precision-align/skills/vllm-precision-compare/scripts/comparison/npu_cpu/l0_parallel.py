"""按单机 TP 的各 rank 实参和权重重放列并行拼接、行并行求和。"""
from __future__ import annotations

from dataclasses import dataclass

from .l0_data import operands
from .l0_modules import flag


PREFIX = 'vllm.model_executor.layers.linear.'
COLUMN = 'vllm.ColumnParallelLinear'
ROW = 'vllm.RowParallelLinear'


@dataclass
class Contribution:
    value: object
    bias: object
    config: dict
    collective: str | None


def local_input(input_):
    return input_


def config(row, size):
    h = row['reference_hint']
    kind = h['kind']
    if kind not in (COLUMN, ROW) or row['module_type'] != PREFIX + kind.split('.')[1]:
        raise ValueError('尚无该 TP 模块的 CPU 等价实现')
    if h['quant_method'] != PREFIX + 'UnquantizedLinearMethod':
        raise ValueError('未核实该 TP 量化方法的 CPU 等价实现')
    for name, expected in [('tp_size', size), ('tp_rank', row['rank'])]:
        if type(h[name]) is not int or h[name] != expected:
            raise ValueError('模块实际 ' + name + ' 与采集拓扑不符')
    if any(type(h[k]) is not int or h[k] <= 0 for k in ('input_size', 'output_size')):
        raise ValueError('TP 模块缺少输入或输出总宽度')
    fields = ('gather_output',) if kind == COLUMN else ('input_is_parallel', 'reduce_results')
    return {'kind': kind, **{k: h[k] for k in ('input_size', 'output_size')},
            **{k: flag(h, k) for k in ('has_bias', 'skip_bias_add', 'return_bias', *fields)}}


def partition(width, size):
    if width % size:
        raise ValueError('TP 逻辑轴不能等分到各 rank')
    return width // size


def column(x, weight, bias, cfg, size, torch):
    width = partition(cfg['output_size'], size)
    if weight.shape != (width, cfg['input_size']) or x.shape[-1] != cfg['input_size']:
        raise ValueError('列并行本地输出分片与输入、权重形状不符')
    value = torch.nn.functional.linear(x, weight, None if cfg['skip_bias_add'] else bias)
    return value, 'all_gather' if cfg['gather_output'] and size > 1 else None


def row_local(x, weight, bias, cfg, size, rank, torch):
    width = partition(cfg['input_size'], size)
    if weight.shape != (cfg['output_size'], width):
        raise ValueError('行并行本地权重分片形状不符')
    expected = width if cfg['input_is_parallel'] else cfg['input_size']
    if x.shape[-1] != expected:
        raise ValueError('行并行输入与实际分片配置不符')
    if not cfg['input_is_parallel']:
        x = x.narrow(-1, rank * width, width)
    fused_bias = bias if rank == 0 and not cfg['skip_bias_add'] else None
    value = torch.nn.functional.linear(x, weight, fused_bias)
    return value, 'all_reduce' if cfg['reduce_results'] and size > 1 else None


def contribution(row, size, torch):
    if row['reference_hint']['kind'] == 'graph.linear':
        from .aclgraph.replay import linear
        return linear(row,size,torch)
    cfg = config(row, size)
    args, kwargs, state = operands(row, torch)
    x = local_input(*args, **kwargs)
    expected_state = {'weight', 'bias'} if cfg['has_bias'] else {'weight'}
    if state.keys() != expected_state:
        raise ValueError('TP 实际参数及缓冲区与未量化线性层的完整状态不符')
    weight, bias = state['weight'], state.get('bias')
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError('TP 偏置与输出宽度不符')
    if cfg['kind'] == COLUMN:
        value, comm = column(x, weight, bias, cfg, size, torch)
    else:
        value, comm = row_local(x, weight, bias, cfg, size, row['rank'], torch)
    return Contribution(value, bias if cfg['skip_bias_add'] else None, cfg, comm)


def collective(contributions, size, torch):
    if contributions.keys() != set(range(size)):
        raise ValueError('通信参考缺少完整的 TP rank 贡献')
    first = contributions[0]
    ordered = [contributions[r] for r in range(size)]
    if any(part.config != first.config or part.collective != first.collective for part in ordered):
        raise ValueError('各 rank 的 TP 布局或通信不一致')
    values = [part.value for part in ordered]
    if any(v.shape != values[0].shape or v.dtype != values[0].dtype for v in values):
        raise ValueError('TP 各本地贡献的 shape/dtype 不兼容')
    if first.collective == 'all_gather':
        return torch.cat(values, dim=-1)
    # CPU 累加使用更高精度，避免选择某一设备特定归约树。
    total = torch.zeros_like(values[0], dtype=torch.float64)
    for value in values:
        total.add_(value)
    return total.to(values[0].dtype)
