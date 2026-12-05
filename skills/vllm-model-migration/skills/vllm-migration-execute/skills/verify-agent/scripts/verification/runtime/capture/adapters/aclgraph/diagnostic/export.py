"""按实际 replay 次序配对边界；同一输入摘要筛选 L1，图标识保持 rank 局部。"""
from ...diagnostic.reference import type_name
from ...diagnostic.snapshots import input_digest

ERRORS = (KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError)


def valid_rows(value,count):
    return value[:count] if getattr(value,'ndim',0)>=2 else value


def input_identity(owner,row,snap,persist):
    if 'state_operator' not in row:
        row['raw_args'] = tuple(valid_rows(v,row['valid_tokens']) for v in row['raw_args'])
        row['raw_kwargs'] = {k:valid_rows(v,row['valid_tokens']) for k,v in row['raw_kwargs'].items()}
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
        kv = tuple(t.valid(length,row['cache_read']) if isinstance(t,History) else t[:length] for t in (k,v))
        row['raw_args'] = (query[:row['valid_tokens']],*kv,scale)
        row['apis'][-1]['args'] = row['raw_args']
    from .state_identity import SELECTORS, binding, match_input
    operator = row.get('state_operator')
    if operator in SELECTORS:
        row['state_row_binding'] = binding(operator,row['raw_args'])
    args,kwargs = (snap.tree(row.pop(k), persist) for k in ('raw_args','raw_kwargs'))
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
        if persist:
            row.update(parameters={k:snap.parameter(v) for k,v in module.named_parameters(recurse=False)},
                       buffers={k:snap.parameter(v) for k,v in module.named_buffers(recurse=False)})
    else:
        op = row.pop('state_operator')
        row.update(module_type=op, training=False, reference_hint={'kind':'graph.state','operator':op})
        if persist:
            row.update(parameters={}, buffers={})


def logical_state_output(row, value):
    op,count = row['reference_hint']['operator'],row['valid_tokens']
    if op == 'ascend.attention_backend':
        return value[:count]
    if op == 'ascend.kv_write':
        return tuple(t[:count] for t in value)
    return (value[0][:count],*value[1:])


def api_rows(owner,snap,row,apis):
    observed = [api if 'uncovered' in api else save_api(api,snap) for api in apis
                if 'output' in api or 'uncovered' in api]
    if not observed or len(observed) != len(apis):
        owner.frame['tensor_errors'].append({'module_path':row['module_path'],'rank':owner.rank,
            'reason':'模块内部 API 已融合、不可观察或未取得完整返回'})
    return observed


def save_row(owner, snap, row, event, end):
    if row['execution'] != end:
        row['execution'] = {'kind':'cross_segment', 'input':row['execution'], 'output':end}
    row['valid_tokens'] = owner.frame['count']
    persist = owner.plan['level'] == 'L0'
    if not persist:
        from .collectives import witnesses
        witnesses(owner,row,snap)
    args,kwargs = input_identity(owner,row,snap,persist)
    if not persist and not any(all(row[k] == v for k,v in t.items()) for t in owner.plan['targets']):
        return
    descriptor(owner,snap,row,persist)
    apis = row.pop('apis')
    value = event['output']
    if row['reference_hint']['kind'] == 'graph.state':
        value = logical_state_output(row,value)
        apis[-1]['output'] = value
    elif isinstance(value,tuple):
        value = tuple(valid_rows(v,row['valid_tokens']) for v in value)
    else:
        value = valid_rows(value,row['valid_tokens'])
    if persist:
        row.update(args=args, kwargs=kwargs, output=snap.output(value))
    else:
        row['graph_apis'] = api_rows(owner,snap,row,apis)
    owner.frame['tensors'].append(row)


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
        row = open_calls.pop(path)
        if 'state_operator' in row:
            row['apis'].append({'operator':row['state_operator'],'execution':source,'args':row['raw_args'],
                                'kwargs':row['raw_kwargs'],'output':event['output']})
        save_row(owner, snap, row, event, source)


def export(owner, snap, counts):
    pending = {}
    seen = set()
    for ordinal, (source,event) in enumerate(owner.events):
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
