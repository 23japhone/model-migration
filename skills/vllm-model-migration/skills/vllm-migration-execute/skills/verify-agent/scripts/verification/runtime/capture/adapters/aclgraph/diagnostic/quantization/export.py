"""Build W8A8 call evidence from replay-ordered producer and consumer snapshots."""
from collections import defaultdict

from ....diagnostic.w8a8 import FORMAT, logical_weight
from .capture import FUSED

GEMM = 'npu.npu_quant_matmul.default'
ERRORS = (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError)


class Calls:
    def __init__(self, events):
        self.by_output = defaultdict(list)
        self.quantizers = defaultdict(list)
        self.collectives = defaultdict(list)
        pending = {}
        for ordinal,(source,event) in enumerate(events):
            side = event['side']
            if side == 'w8a8_input':
                pending[event['call_id']] = (source,event)
            if side == 'w8a8_output':
                pair = pending.pop(event['call_id'],None)
                if pair is not None and source == pair[0]:
                    self.add(ordinal, source, pair[1], event)

    def add(self, ordinal, source, before, after):
        name = before['operator']
        entry = {'operator':name,'execution':source,'ordinal':ordinal,'path':before['path'],
                 'inputs':before['fields'],'outputs':after['fields'],
                 'input_links':before['links'],'output_links':after['links']}
        key = after['links']['output']
        if key is not None:
            from ..collectives import OPERATORS
            index = self.by_output if name == GEMM else self.collectives if name in OPERATORS else self.quantizers
            index[key].append(entry)

    def communication(self, row, output, end, tp):
        from ..collectives import bind_w8a8
        eligible = [c for c in self.collectives.get(output, ()) if row['ordinal'] < c['ordinal'] < end
                    and c['path'] in (None,row['module_path'])]
        return bind_w8a8(tp, eligible)

    def gemm(self, row, output, end, *, local_only=False):
        candidates = self.by_output.get(output, ()) if not local_only else (
            c for values in self.by_output.values() for c in values if c['path'] == row['module_path'])
        eligible = [c for c in candidates if row['ordinal'] < c['ordinal'] < end
                    and c['path'] in (None,row['module_path'])]
        if len(eligible) != 1:
            raise ValueError('原图缺少唯一绑定到 Dense 返回的量化 GEMM')
        return eligible[0]

    def producer(self, gemm, row):
        values = self.quantizers.get(gemm['input_links']['input'], ())
        eligible = [q for q in values if q['ordinal'] < gemm['ordinal']
                    and q['path'] in (None,row['module_path'])
                    and (q['ordinal'] > row['ordinal'] or q['operator'] in FUSED)]
        if len(eligible) != 1:
            raise ValueError('原图缺少唯一生产 GEMM 激活的量化调用')
        quant, = eligible
        if quant['output_links']['token_scale'] != gemm['input_links']['token_scale']:
            raise ValueError('逐 token scale 与 GEMM 实际消费的来源不同')
        return quant


def token_rows(value, count):
    if value is None:
        return None
    window = count if isinstance(count, slice) else slice(0, count)
    if value.ndim != 2 or value.size(0) < window.stop:
        raise ValueError('图 W8A8 激活缺少实际有效 Token 行')
    return value[window]


def scale_rows(value, physical, count):
    if value is None:
        return None
    if tuple(value.shape) not in ((physical,), (physical,1)):
        raise ValueError('图 W8A8 逐 token scale 与物理激活行数不同')
    window = count if isinstance(count, slice) else slice(0, count)
    return value[window].reshape(-1)


def quantize(entry, snap, count):
    name = entry['operator']
    operands = entry['inputs']
    capture = {**operands, **entry['outputs']}
    for key in ('input','output','residual','residual_output'):
        if key in capture:
            capture[key] = token_rows(capture[key], count)
    if 'token_scale' in capture:
        capture['token_scale'] = scale_rows(capture['token_scale'], operands['input'].size(0), count)
    return {'operator':name,'execution':entry['execution'],**{key:snap.tree(value) for key,value in capture.items()}}


def matmul(entry, module, snap, count):
    values = entry['inputs']
    weight, layout = logical_weight(values['weight'])
    if layout != values['weight_layout']:
        raise ValueError('图 GEMM 权重观察副本没有保留实际存储布局')
    y = entry['outputs']['output']
    return {'operator':entry['operator'],'execution':entry['execution'],
            'input':snap.tree(token_rows(values['input'],count)),
            'token_scale':snap.tree(scale_rows(values['token_scale'],values['input'].size(0),count)),
            'weight':snap.parameter(weight),'weight_layout':layout,'weight_scale':snap.parameter(module.weight_scale),
            'deq_scale':snap.parameter(values['deq_scale']),'bias':snap.tree(values['bias']),
            'output_dtype':str(y.dtype).removeprefix('torch.'),'dtype_arg':values['dtype_arg'],
            'output':snap.tree(token_rows(y,count))}


def evidence(owner, row, event, ordinal, snap, *, peer=False):
    module, hint = owner.modules[row['module_path']]
    mode = hint['mode']
    result = {'format':FORMAT,'mode':mode,'graph':owner.frame.get('graph_mode')}
    scope = owner.plan.get('w8a8_mode')
    if scope != mode or owner.rank not in range(owner.tp_size):
        return {**result,'issue':'实际图 W8A8 配方或 TP rank 与冻结诊断不同'}
    returned = bool(getattr(module,'return_bias',False) and getattr(module,'skip_bias_add',False))
    if returned and module.bias is not None:
        result['returned_bias'] = snap.parameter(module.bias)
    window = slice(*row.get('token_range', [0, row['valid_tokens']]))
    output, end = event['w8a8_output'], ordinal
    collective = None
    if owner.tp_size > 1:
        from ....diagnostic.w8a8_tp import describe, operation
        try:
            result['tp'] = describe(module,owner.rank,owner.tp_size,snap)
        except ERRORS as error:
            return {**result,'issue':str(error)}
        if operation(result['tp']):
            collective = bind_collective(owner.quantized_calls, result, row, output, end)
            if collective:
                output, end = collective['input_links']['input'], collective['ordinal']
    try:
        gemm = owner.quantized_calls.gemm(row,output,end,local_only='collective_issue' in result)
        require_execution(gemm,result['graph'])
        result['matmul'] = gemm_evidence(gemm,module,snap,window,peer)
    except ERRORS as error:
        return {**result,'issue':str(error)}
    if collective:
        try:
            result['collective'] = save_collective(collective,result,row,snap)
        except ERRORS as error:
            result['collective_issue'] = str(error)
    if peer:
        return result
    try:
        producer = owner.quantized_calls.producer(gemm,row)
        require_execution(producer,result['graph'])
        result['quantize'] = quantize(producer,snap,window)
    except ERRORS as error:
        result['quantize_issue'] = str(error)
    return result


def gemm_evidence(entry, module, snap, count, peer):
    if peer:
        return {'execution':entry['execution'],'output':snap.tree(token_rows(entry['outputs']['output'],count))}
    return matmul(entry,module,snap,count)


def bind_collective(calls, result, row, output, end):
    try:
        return calls.communication(row, output, end, result['tp'])
    except ERRORS as error:
        result['collective_issue'] = str(error)
        return None


def save_collective(call, result, row, snap):
    from ..collectives import OPERATORS
    require_execution(call, result['graph'])
    count = slice(*row.get('token_range', [0, row['valid_tokens']]))
    value, group = (call['inputs'][key] for key in ('input','group'))
    return {'operator':OPERATORS[call['operator']],'members':group['ranks'],
            'group_name':group['name'],'index':0,'execution':call['execution'],
            'input':snap.tree(token_rows(value,count)),'output':snap.tree(token_rows(call['outputs']['output'],count))}


def require_execution(entry, graph):
    if graph == 'FULL' and entry['execution']['kind'] != 'graph':
        raise ValueError('FULL W8A8 算子缺少所属整图 replay')


def native_call(entry, args, kwargs, output):
    return {**{key:entry[key] for key in ('operator','execution')},
            'args':{'kind':'tuple','items':args},'kwargs':{'kind':'dict','items':kwargs},'output':output}


def dtype_node(value):
    return {'kind':'torch_dtype','value':value}


def isolated_apis(call):
    result = []
    quant = call.get('quantize')
    if quant and quant['operator'] == 'npu.npu_dynamic_quant.default':
        kwargs = {'dst_type':dtype_node(quant['dtype_arg'])} if quant['dtype_arg'] else {}
        outputs = {'kind':'tuple','items':[quant['output'],quant['token_scale']]}
        result.append(native_call(quant,[quant['input']],kwargs,outputs))
    gemm = call.get('matmul')
    if gemm and gemm['weight_layout'] == 'ND':
        kwargs = {'bias':gemm['bias'],'pertoken_scale':gemm['token_scale']}
        if gemm['dtype_arg']:
            kwargs['output_dtype'] = dtype_node(gemm['dtype_arg'])
        args = [gemm[key] for key in ('input','weight','deq_scale')]
        result.append(native_call(gemm,args,kwargs,gemm['output']))
    return result


def isolated_gaps(call, apis):
    available = {api['operator'] for api in apis}
    return [{'api':call[part]['operator'],'reason':'缺少保真实参和输出的原生 acc_check 映射'}
            for part in ('quantize','matmul') if part in call and call[part]['operator'] not in available]
