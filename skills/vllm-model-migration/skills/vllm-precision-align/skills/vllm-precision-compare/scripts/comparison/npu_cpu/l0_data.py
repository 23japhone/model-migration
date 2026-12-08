"""校验前向张量原件、树结构和跨两次采集可复核的输入身份。"""
from decimal import Decimal
import hashlib
import json
import pickle

from ..evidence import path_of
from ..tensor.artifacts import read_tensor
from ..tensor.contract import numbers
from ..tensor.tolerance import Captured, scale_grid


DATA_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError,
               IndexError, EOFError, OverflowError, pickle.UnpicklingError)


def children(node):
    kind = node.get('kind')
    items = node.get('items')
    if kind == 'dict' and isinstance(items, dict):
        return items
    if kind in ('list', 'tuple') and isinstance(items, list):
        return items
    raise ValueError('缺少调用实物或容器节点无效：' + str(node.get('reason', kind)))


def convert(node, tensor):
    if isinstance(node, Decimal):
        return float(node)
    if not isinstance(node, dict):
        if type(node) not in (bool, int, float, str, type(None)):
            raise ValueError('不支持的参数类型')
        return node
    if node.get('kind') == 'tensor':
        return tensor(node)
    items = children(node)
    if isinstance(items, dict):
        return {k: convert(v, tensor) for k, v in items.items()}
    values = [convert(v, tensor) for v in items]
    return tuple(values) if node['kind'] == 'tuple' else values


def projection(node):
    if not isinstance(node, dict):
        return float(node) if isinstance(node, Decimal) else node
    if node.get('kind') == 'tensor':
        return {k: node[k] for k in ('kind', 'dtype', 'shape', 'value_sha256')}
    items = children(node)
    projected = ({k: projection(v) for k, v in items.items()} if isinstance(items, dict)
                 else [projection(v) for v in items])
    return {'kind': node['kind'], 'items': projected}


def check_inputs(row):
    payload = {k: projection(row[k]) for k in ('args', 'kwargs')}
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != row.get('physical_input_sha256',row['input_sha256']):
        raise ValueError('模块前向输入的内容摘要不匹配')
    if 'physical_input_sha256' in row:
        from .aclgraph.state_identity import verify
        verify(row,payload)


def load(node, torch):
    if not isinstance(node, dict) or node.get('kind') != 'tensor':
        raise ValueError('缺少张量原件')
    try:
        value = read_tensor(path_of(node['path']), node['sha256'], torch)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{node['path']}：{exc}") from exc
    if type(value) not in (torch.Tensor, torch.nn.Parameter) or value.device.type != 'cpu':
        raise ValueError('原件应为 CPU 上的单个张量')
    if value.layout != torch.strided or value.is_complex() or value.is_quantized:
        raise ValueError('当前只支持普通稠密实数张量')
    if not numbers(node['shape']) or node['shape'] != list(value.shape) or node['dtype'] != str(value.dtype)[6:]:
        raise ValueError('原件的 shape/dtype 与记录不符')
    flat = value.detach().contiguous().reshape(-1).view(torch.uint8)
    if hashlib.sha256(flat.numpy()).hexdigest() != node['value_sha256']:
        raise ValueError('张量值的摘要不匹配：' + node['path'])
    return Captured(value.detach(), scale(node, torch))


def scale(node, torch):
    if not node['dtype'].startswith('float8'):
        return 1.
    if 'fp8_scale' in node:
        return scale_grid(node['fp8_scale'], node['shape'], torch)
    if node.get('fp8_scaled') is False:
        return 1.
    raise ValueError('FP8 原件缺少 fp8_scale 或明确的无缩放证据')


def argument_tensor(node, torch):
    capture = load(node, torch)
    # 任意量化模块的内部累积精度、反量化顺序不能从量化值猜测。
    if node['dtype'].startswith('float8') and node.get('fp8_scaled') is not False:
        raise ValueError('FP8 模块输入还需要与该模块计算一致的反量化参考')
    return capture.tensor


def arguments(row, torch):
    check_inputs(row)
    def operand(node):
        return argument_tensor(node, torch)
    args, kwargs = (convert(row[key], operand) for key in ('args', 'kwargs'))
    if not isinstance(args, tuple) or not isinstance(kwargs, dict):
        raise ValueError('模块 args/kwargs 容器无效')
    return args, kwargs


def operands(row, torch):
    args, kwargs = arguments(row, torch)
    params, buffers = row['parameters'], row['buffers']
    if not isinstance(params, dict) or not isinstance(buffers, dict) or params.keys() & buffers.keys():
        raise ValueError('模块参数及缓冲区清单不完整或重复')
    return args, kwargs, {k: argument_tensor(v, torch) for k, v in (params | buffers).items()}
