"""按实际 replay 次序配对边界；同一输入摘要筛选 L1，图标识保持 rank 局部。"""
from ...diagnostic.reference import type_name
from ...diagnostic.snapshots import input_digest
from .quantization import export as quantization

ERRORS = (KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError)
TARGET = ('rank','module_path','occurrence','input_sha256')


def valid_rows(value, window):
    return value[window] if getattr(value, 'ndim', 0) >= 2 else value


def input_identity(owner,row,snap,persist):
    from .member import state_inputs
    window = slice(*row['token_range'])
    state_inputs(owner, row, window)
    if 'state_operator' not in row:
        row['raw_args'] = tuple(valid_rows(v,window) for v in row['raw_args'])
        row['raw_kwargs'] = {k:valid_rows(v,window) for k,v in row['raw_kwargs'].items()}
    if row.get('state_operator') == 'ascend.gdn_conv':
        *operands,selector = row['raw_args']
        selector.verify(owner,operands[4],owner.frame['count'],operands[6])
        row['raw_args'] = tuple(operands)
        row['apis'][-1]['args'] = row['raw_args']
    if row.get('state_operator') == 'ascend.attention_backend':
        from .attention import History
        query,k,v,scale,origin = row['raw_args']
        length = len(owner.plan['prefix_token_ids'])
        row['cache_read'] = origin.match(owner,length,row['valid_tokens'],scale,k if isinstance(k,History) else None)
        kv = tuple(t.valid(length,row['cache_read']) if isinstance(t,History) else t[window] for t in (k,v))
        row['raw_args'] = (query[window],*kv,scale)
        row['apis'][-1]['args'] = row['raw_args']
    from .state_identity import SELECTORS, binding, match_input
    operator = row.get('state_operator')
    if operator in SELECTORS:
        row['state_row_binding'] = binding(operator,row['raw_args'])
    args,kwargs = (snap.tree(row[k], persist) for k in ('raw_args','raw_kwargs'))
    raw = input_digest(args, kwargs)
    row['input_sha256'] = raw
    if operator in SELECTORS:
        row['physical_input_sha256'] = raw
        row['input_sha256'] = match_input(operator,args,kwargs)
    return args,kwargs


def descriptor(owner,snap,row,persist):
    path = row['module_path']
    if path in owner.modules:
        module, desc = owner.modules[path]
        row.update(module_type=type_name(module), training=module.training, reference_hint=desc)
        if persist and desc['kind'] != 'w8a8.linear':
            row.update(parameters={k:snap.parameter(v) for k,v in module.named_parameters(recurse=False)},
                       buffers={k:snap.parameter(v) for k,v in module.named_buffers(recurse=False)})
    else:
        op = row.pop('state_operator')
        row.update(module_type=op, training=False, reference_hint={'kind':'graph.state','operator':op})
        if persist:
            row.update(parameters={}, buffers={})


def logical_state_output(row, value):
    op = row['reference_hint']['operator']
    window = slice(*row['token_range'])
    if op == 'ascend.attention_backend':
        return value[window]
    if op == 'ascend.kv_write':
        return tuple(t[window] for t in value)
    return (value[0][window], *(state[row['member_row']] for state in value[1:]))


def api_rows(owner,snap,row,apis):
    observed = [api if 'uncovered' in api else save_api(api,snap) for api in apis
                if 'output' in api or 'uncovered' in api]
    if not observed or len(observed) != len(apis):
        owner.frame['tensor_errors'].append({'module_path':row['module_path'],'rank':owner.rank,
            'reason':'模块内部 API 已融合、不可观察或未取得完整返回'})
    return observed


def save_row(owner, snap, row, event, end, ordinal):
    if row['execution'] != end:
        row['execution'] = {'kind':'cross_segment', 'input':row['execution'], 'output':end}
    row['valid_tokens'] = owner.frame['count']
    row['token_range'] = owner.frame.get('token_range', [0, row['valid_tokens']])
    row['member_row'] = owner.frame.get('batch_row', 0)
    if getattr(owner, 'eager', False):
        row['state_backend'] = 'eager'
    persist = owner.plan['level'] == 'L0'
    w8a8 = row['module_path'] in owner.quantized
    if not persist and not w8a8:
        from .collectives import witnesses
        witnesses(owner,row,snap)
    args,kwargs = input_identity(owner,row,snap,persist)
    identity = {k:row[k] for k in TARGET}
    selected = identity in owner.plan['targets']
    peer = not selected and identity in owner.plan.get('w8a8_peers', [])
    if not (persist or selected or peer):
        return
    save_module(owner,snap,row,event,ordinal,(args,kwargs),persist,peer,w8a8)


def save_module(owner, snap, row, event, ordinal, inputs, persist, peer, w8a8):
    if w8a8 and not persist:
        # The W8A8 CPU subprocess repeats the L0 input proof.
        inputs = tuple(snap.tree(row[k], True) for k in ('raw_args', 'raw_kwargs'))
    del row['raw_args'],row['raw_kwargs']
    descriptor(owner,snap,row,persist)
    apis = row.pop('apis')
    value = module_output(row,event['output'],apis)
    if persist or w8a8:
        row.update(args=inputs[0],kwargs=inputs[1],output=snap.output(value))
    if w8a8:
        save_w8a8(owner,snap,row,event,ordinal,persist,peer)
        if peer:
            row['w8a8_peer'] = True
    elif not persist:
        row['graph_apis'] = api_rows(owner,snap,row,apis)
    owner.frame['tensors'].append(row)


def module_output(row, value, apis):
    if row['reference_hint']['kind'] == 'graph.state':
        value = logical_state_output(row,value)
        apis[-1]['output'] = value
        return value
    window = slice(*row['token_range'])
    if isinstance(value,tuple):
        return tuple(valid_rows(v,window) for v in value)
    return valid_rows(value,window)


def save_w8a8(owner, snap, row, event, ordinal, persist, peer):
    row['w8a8'] = quantization.evidence(owner,row,event,ordinal,snap,peer=peer)
    row['graph_apis'] = []
    if not (persist or peer):
        row['graph_apis'] = quantization.isolated_apis(row['w8a8'])
        row['native_gaps'] = quantization.isolated_gaps(row['w8a8'],row['graph_apis'])
        if not row['graph_apis']:
            row['isolated_unavailable'] = '该图 W8A8 调用缺少可投影的原生 acc_check 签名'


def save_api(api, snap):
    return {**api, 'args':snap.tree(api['args']), 'kwargs':snap.tree(api['kwargs']), 'output':snap.output(api['output'])}


def process(owner, snap, counts, open_calls, source, event, ordinal):
    path, side = event['path'], event['side']
    if side == 'input':
        if path in open_calls:
            raise ValueError('模块输入边界重复或前一调用缺少输出')
        row = {'rank':owner.rank,'module_path':path,'ordinal':ordinal,'occurrence':counts[path],
               'execution':source,'raw_args':event['args'],'raw_kwargs':event['kwargs'],'apis':[]}
        if 'operator' in event:
            row['state_operator'] = event['operator']
        open_calls[path] = row
        counts[path] += 1
    elif path not in open_calls:
        raise ValueError('模块输入观察点缺失，无法绑定该模块的输出或内部 API')
    elif side == 'opaque':
        open_calls[path]['apis'].append({'operator':event['operator'],'execution':source,
                                       'uncovered':'此执行范围内的 API 尚未适配 CPU 对照'})
    elif side == 'api_input':
        open_calls[path]['apis'].append({k:event[k] for k in ('operator','args','kwargs','group') if k in event} | {'execution':source})
    elif side == 'api_output':
        api = open_calls[path]['apis'][-1]
        if api['operator'] != event['operator'] or api['execution'] != source or 'output' in api:
            raise ValueError('API 输入输出不属于同一执行边界')
        api['output'] = event['output']
    elif side == 'output':
        complete_row(owner,snap,open_calls.pop(path),source,event,ordinal)


def complete_row(owner, snap, row, source, event, ordinal):
    if 'state_operator' in row:
        row['apis'].append({'operator':row['state_operator'],'execution':source,'args':row['raw_args'],
                            'kwargs':row['raw_kwargs'],'output':event['output']})
    save_row(owner,snap,row,event,source,ordinal)


def export(owner, snap, counts):
    pending = {}
    seen = set()
    owner.quantized_calls = quantization.Calls(owner.events) if owner.quantized else None
    for ordinal, (source,event) in enumerate(owner.events):
        if event['side'] in ('w8a8_input','w8a8_output'):
            continue
        path = event['path']
        try:
            process(owner,snap,counts,pending,source,event,ordinal)
            if event['side'] == 'output':
                seen.add(path)
        except ERRORS as error:
            owner.frame['tensor_errors'].append({'module_path':path,'rank':owner.rank,'reason':str(error)})
    if owner.plan['level'] == 'L0':
        absent = (owner.expected - seen) | pending.keys()
    else:
        absent = {t['module_path'] for t in owner.plan['targets'] if t['rank']==owner.rank and not any(
            all(row[k]==v for k,v in t.items()) for row in owner.frame['tensors'])}
    owner.frame['tensor_errors'].extend({'module_path':p,'rank':owner.rank,'reason':'未复现完整、同输入的执行边界'}
                                       for p in sorted(absent))
