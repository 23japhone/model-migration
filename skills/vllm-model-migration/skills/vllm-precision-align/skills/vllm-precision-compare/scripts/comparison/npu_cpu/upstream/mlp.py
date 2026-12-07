"""独立和嵌套前向共用同一 CPU 参考；只通过真实父子关系取得权重。"""
from collections import Counter, defaultdict

from ..l0_data import load
from . import providers, transformers_mlp

ROLES = ('gate_up_proj', 'act_fn', 'down_proj')


def index_children(rows):
    children = defaultdict(list)
    ordinals = Counter()
    for row in rows:
        if not isinstance(row, dict):
            continue
        fid, rank, ordinal = (row.get(k) for k in ('forward_id', 'rank', 'ordinal'))
        if not isinstance(fid, str) or type(rank) is not int or type(ordinal) is not int:
            continue
        ordinals[fid, rank, ordinal] += 1
        link = row.get('parent_call')
        if isinstance(link, dict) and type(link.get('parent')) is int:
            children[fid, rank, link['parent']].append((link.get('role'), row))
    return {key: rows for key, rows in children.items() if ordinals[key] == 1}


def validate(row, size):
    hint = row['upstream_mlp']
    if 'unavailable' in hint:
        raise ValueError(hint['unavailable'])
    layout = (hint['format'], hint['weight_order'], hint['weight_axis'], hint['activation_dtype'], hint['projection_dtype'])
    if size != 1 or row['training'] is not False or layout != ('packed-swiglu-v1', ['gate_proj','up_proj'], 0, 'float32','bfloat16'):
        raise ValueError('缺少单卡 BF16 门控 MLP 布局和融合精度证据')
    return hint


def weight(child, torch):
    if child['parameters'].keys() != {'weight'} or child['buffers']:
        raise ValueError('门控 MLP 投影需要完整无偏置权重')
    value = load(child['parameters']['weight'], torch).tensor
    if value.dtype != torch.bfloat16 or value.ndim != 2:
        raise ValueError('门控投影需要二维 BF16 权重')
    return value


def weights(rows, parent, hint, torch):
    ordered = sorted(rows, key=lambda item: item[1]['ordinal'])
    if [role for role, _ in ordered] != list(ROLES):
        raise ValueError('缺少唯一且顺序一致的门控 MLP 子调用')
    lower = parent['ordinal']
    for role, child in ordered:
        if not lower < child['ordinal'] <= parent['last_ordinal'] or child['module_type'] != hint['child_types'][role]:
            raise ValueError('子调用越界或类型不符 ' + role)
        lower = child['ordinal']
    packed, down = (weight(ordered[i][1], torch) for i in (0, 2))
    cfg = hint['config']
    hidden, inner = cfg['hidden_size'], cfg['intermediate_size']
    if packed.shape != (2*inner, hidden) or down.shape != (hidden, inner):
        raise ValueError('现场 gate/up 合并轴或降维权重与配置不同')
    return packed, down


def input_value(name, args, kwargs, torch):
    if len(args) == 1 and not kwargs:
        value, = args
    elif not args and set(kwargs) == {name}:
        value = kwargs[name]
    else:
        raise ValueError('门控 MLP 需要唯一的实际输入')
    if not torch.is_tensor(value) or value.dtype != torch.bfloat16:
        raise ValueError('门控 MLP 需要 BF16 输入')
    return value


class MissingFramework(ValueError):
    """当前 CPU 解释器缺少候选包；与布局、执行或数值错误分开处理。"""


class Replay:
    def __init__(self, capture, size, torch):
        self.children = index_children(capture['modules'])
        self.size = size
        self.torch = torch
        self.models = {}
        self.routes = {}

    def select(self, row, hint):
        typ, path = row['module_type'], row['module_path']
        config = tuple(sorted(hint['config'].items()))
        key = (typ, hint['forward_sha256'], config, path)
        if key not in self.routes:
            route = providers.vllm_parent(typ, hint)
            if route is None:
                try:
                    if config not in self.models:
                        self.models[config] = transformers_mlp.skeleton(config, self.torch)
                    route = transformers_mlp.discover(self.models[config], path, self.torch)
                except ModuleNotFoundError as error:
                    if error.name == 'transformers':
                        raise MissingFramework('缺少可用的 vLLM 父前向和 Transformers 包') from error
                    raise ValueError('Transformers 依赖不完整：' + str(error)) from error
                except ImportError as error:
                    raise ValueError('缺少可执行上游 MLP 的 CPU 环境：' + str(error)) from error
            self.routes[key] = route
        return self.routes[key]

    def compute(self, row, *args, **kwargs):
        hint = validate(row, self.size)
        x = input_value(hint['argument'], args, kwargs, self.torch)
        key = (row['forward_id'], row['rank'], row['ordinal'])
        if key not in self.children:
            raise ValueError('门控 MLP 缺少唯一父调用及子调用记录')
        children = self.children[key]
        bound = weights(children, row, hint, self.torch)
        parent, info = self.select(row, hint)
        run = providers.vllm_forward if info['package'] == 'vllm' else transformers_mlp.execute
        y = run(parent, self.torch, bound, x)
        reference = {**info, 'weight_order': hint['weight_order'], 'weight_axis': hint['weight_axis'],
                     'activation_dtype': hint['activation_dtype'], 'projection_dtype': hint['projection_dtype']}
        return y, {'basis': info['package'] + '_mlp_forward', 'reference': reference}
