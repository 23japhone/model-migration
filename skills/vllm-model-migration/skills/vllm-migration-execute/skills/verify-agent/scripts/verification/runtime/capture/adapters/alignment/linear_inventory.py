"""从实际执行的原生稠密线性层、输入输出和本地权重生成每个 rank 的分片清单。"""
from collections import Counter
from functools import partial
import sys


def replicated():
    return {'kind':'replicated'}


def shard(axis, rank, local, total):
    return {'kind':'shard', 'axis':axis, 'start':rank * local, 'stop':(rank + 1) * local, 'global_size':total}


def packed(module, rank, axis):
    if module.v_head_size != module.head_size or module.gather_output:
        raise ValueError('异构 V 头宽或 gather 后 packed 输出需要显式复核布局')
    q = rank * module.num_heads
    kv = (rank // module.num_kv_head_replicas) * module.num_kv_heads
    heads = list(range(kv, kv + module.num_kv_heads))
    return {'kind':'packed_qkv', 'axis':axis, 'head_dim':module.head_size,
            'num_q_heads':module.total_num_heads, 'num_kv_heads':module.total_num_kv_heads,
            'q':list(range(q,q + module.num_heads)), 'k':heads, 'v':heads}


LINEAR_CLASSES = {'ReplicatedLinear', 'ColumnParallelLinear', 'RowParallelLinear', 'QKVParallelLinear'}
LINEAR_PATHS = {('input_args', 0): 'x', ('parameters', 'weight'): 'w', ('parameters', 'bias'): 'b',
                ('output', 0): 'y', ('output', 1): 'b', ('input_kwargs', 'x'): 'x',
                ('input_kwargs', 'input_'): 'x'}


def standard_linear(module):
    cls = type(module)
    linear = sys.modules.get('vllm.model_executor.layers.linear')
    if cls.__name__ in LINEAR_CLASSES and cls is getattr(linear, cls.__name__, None):
        if type(getattr(module, 'quant_method', None)) is getattr(linear, 'UnquantizedLinearMethod', None):
            return cls.__name__
    return None


def row_partition(m, rank, key, axis):
    weight = shard(1, rank, m.input_size_per_partition, m.input_size)
    if key == 'w':
        return weight
    if key == 'x' and m.input_is_parallel:
        return {**weight, 'axis':axis}
    if key == 'y' and not m.reduce_results:
        return {**weight, 'kind':'partial', 'reduction':'sum'}
    return replicated()


def linear_partition(kind, m, rank, world, key, axis):
    if kind == 'ReplicatedLinear':
        return replicated()
    if (m.tp_rank, m.tp_size) != (rank, world):
        raise ValueError('模块的实际 TP 分组与 worker 不同')
    if kind == 'RowParallelLinear':
        return row_partition(m, rank, key, axis)
    if key == 'x':
        return replicated()
    axis = axis if key == 'y' else 0
    if kind == 'QKVParallelLinear':
        return packed(m, rank, axis)
    if kind != 'ColumnParallelLinear':
        raise ValueError('未知稠密线性层布局')
    if key == 'y' and m.gather_output:
        return replicated()
    return shard(axis, rank, m.output_size_per_partition, m.output_size)


def slot(name, role, selection, desc, shape):
    if desc['kind'] == 'shard' and shape[desc['axis']] != desc['stop'] - desc['start']:
        raise ValueError('真实张量宽度与分片端点不同')
    if desc['kind'] == 'packed_qkv':
        width = sum(len(desc[k]) for k in ('q','k','v')) * desc['head_dim']
        if width != shape[desc['axis']]:
            raise ValueError('真实张量宽度与 QKV 分片不同')
    return {'id':name,'path':selection,'role':role,'partition':desc}


def linear_call(path, occurrence, kind, module, args, out, rank, world):
    y = out[0] if isinstance(out, tuple) else out
    slots = []
    values = [('x', 'input', ['input_args',0], args[0]),
              ('w', 'weight', ['parameters','weight'], module.weight)]
    if module.bias is not None and not module.skip_bias_add:
        values.append(('b', 'weight', ['parameters','bias'], module.bias))
    values.append(('y', 'output', ['output',0], y))
    for key, role, selection, value in values:
        desc = linear_partition(kind, module, rank, world, key, len(value.shape)-1)
        slots.append(slot(key, role, selection, desc, value.shape))
    owner,_,name = path.rpartition('.')
    call = {'id':path if occurrence == 0 else f'{path}#{occurrence}', 'kind':'module',
            'occurrence':occurrence, 'owner':owner,'name':name,'slots':slots}
    if not module.skip_bias_add and local_linear(kind,module,world):
        inputs = {'x':'x','weight':'w'}
        if module.bias is not None:
            inputs['bias'] = 'b'
        call['cpu_reference'] = {'op':'linear','inputs':inputs,'output':'y'}
    return call


def local_linear(kind, module, world):
    if world == 1 or kind == 'ReplicatedLinear':
        return True
    if kind in ('ColumnParallelLinear','QKVParallelLinear'):
        return not module.gather_output
    return False


class Inventory:
    def __init__(self, model, rank, world):
        from .norm_inventory import hidden_width, standard_norm
        self.hidden_width = hidden_width(model)
        self.modules = []
        self.rank,self.world = rank,world
        self.seen = False
        self.calls = []
        self.uncovered = []
        self.counts = Counter()
        for path,module in model.named_modules():
            kind = standard_linear(module)
            if kind:
                self.modules.append((path,module,kind))
            elif standard_norm(path, module):
                self.modules.append((path, module, 'RMSNorm'))
            elif path and not list(module.children()):
                self.uncovered.append(path + '：未自动映射 ' + type(module).__name__)

    def observe(self, stack):
        if self.seen:
            return
        self.seen = True
        for path,module,kind in self.modules:
            hook = module.register_forward_hook(partial(self.on_forward,path,kind))
            stack.callback(hook.remove)

    def on_forward(self, path, kind, module, args, output):
        occurrence = self.counts[path]
        self.counts[path] += 1
        try:
            if kind == 'RMSNorm':
                from .norm_inventory import norm_call
                call = norm_call(path, occurrence, module, args, output, self.hidden_width)
            else:
                call = linear_call(path,occurrence,kind,module,args,output,self.rank,self.world)
            self.calls.append(call)
        except (ValueError, TypeError, IndexError, AttributeError, RuntimeError, KeyError) as error:
            self.uncovered.append(path + '：' + str(error))


def combine(inventories):
    indexed = [{row['id']:row for row in rank['calls']} for rank in inventories]
    gaps = set(reason for rank in inventories for reason in rank['uncovered'])
    result = []
    for key in dict.fromkeys(k for index in indexed for k in index):
        rows = [rank.get(key) for rank in indexed]
        if not all(rows):
            gaps.add(key + '：部分 rank 缺少实测调用')
            continue
        first = rows[0]
        try:
            slots = merge_slots(rows)
            result.append({**first,'slots':slots})
        except ValueError as error:
            gaps.add(key + '：' + str(error))
    return result,sorted(gaps)


def merge_slots(calls):
    signatures = [[(s['id'],s['role'],s['path']) for s in row['slots']] for row in calls]
    if any(sig != signatures[0] for sig in signatures[1:]):
        raise ValueError('各 rank 的实际槽位不同')
    result = []
    for slots in zip(*(c['slots'] for c in calls)):
        entry = {k:v for k,v in slots[0].items() if k != 'partition'}
        result.append({**entry,'tp_layout':[s['partition'] for s in slots]})
    return result
