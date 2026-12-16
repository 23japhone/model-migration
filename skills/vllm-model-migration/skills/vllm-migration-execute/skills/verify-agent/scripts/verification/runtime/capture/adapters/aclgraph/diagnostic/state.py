"""在已核实 Ascend 后端的实际调用处抓取 K/V、卷积和递归写回。"""
from functools import wraps

from ...decode_cache.hooks import Names, bind_method, replace_method
from ...decode_cache.runtime import validate_backend


def state_call(owner, path, operator, inputs, run, outputs):
    binding = owner.binding()
    if binding is None:
        return run()
    try:
        args = inputs()
        owner.event(binding,path,'input',args=args,kwargs={},operator=operator)
    except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as exc:
        binding['errors'].append({'module_path':path,'reason':str(exc)})
        return run()
    value = run()
    try:
        owner.event(binding,path,'output',output=outputs(value))
    except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as exc:
        binding['errors'].append({'module_path':path,'reason':str(exc)})
    return value


def selected(cache, rows):
    return cache.index_select(0, rows.reshape(-1).long().clamp(0, cache.shape[0]-1))


def kv_after(kw):
    slots = kw['slot_mapping'].reshape(-1).long()
    result = []
    for name in ('key','value'):
        cache = kw[name+'_cache']
        if cache.ndim != 4:
            raise ValueError('仅适配四维未量化 K/V 缓存')
        safe = slots.clamp(0, cache.shape[0]*cache.shape[1]-1)
        result.append(cache[safe // cache.shape[1], safe % cache.shape[1]])
    return tuple(result)


def attention(owner, module, path):
    from .attention import install as install_output
    install_output(owner,module,path)
    impl = module.impl
    op = 'reshape_and_cache'
    path += '.' + op
    owner.expected.add(path)
    for method in ('reshape_and_cache', 'do_kv_cache_update'):
        device = getattr(impl,method).__func__.__globals__['DeviceOperator']
        def wrapper(native):
            @wraps(native)
            def observed(*args, **kw):
                def inputs():
                    cache = kw['key_cache']
                    return kw['key'], kw['value'], kw['slot_mapping'], cache.shape[0]*cache.shape[1]
                return state_call(owner,path,'ascend.kv_write', inputs, lambda:native(*args, **kw), lambda _:kv_after(kw))
            return observed
        bind_method(owner.scopes,impl,method,'DeviceOperator',Names(device,reshape_and_cache=wrapper(device.reshape_and_cache)))


def convolution(owner, path, module, namespace, native):
    @wraps(native)
    def observed(*args, **kw):
        from .conv_route import Selection
        def rows():
            meta = namespace['get_forward_context']().attn_metadata[module.prefix]
            return meta.non_spec_state_indices_tensor.reshape(-1)
        def inputs():
            meta = namespace['get_forward_context']().attn_metadata[module.prefix]
            initial = meta.has_initial_state
            if kw['run_mode'] == 1:
                initial = rows().new_ones(rows().shape)
            return (args[1], args[2], kw.get('bias_opt'), selected(kw['conv_state'], rows()), rows(),
                    kw['conv_state'].shape[0], initial.reshape(-1), kw['activation_mode'],Selection(owner,path,kw))
        return state_call(owner,path,'ascend.gdn_conv',inputs,lambda:native(*args,**kw),
                          lambda _:(args[0], selected(kw['conv_state'],rows())))
    return observed


def recurrent(owner, path, native):
    @wraps(native)
    def observed(*args, **kw):
        def initial():
            return selected(kw['state'], kw['ssm_state_indices'])
        def inputs():
            return (*(kw[k] for k in ('query','key','value','g','beta')), initial(), kw['scale'], False,
                    kw['ssm_state_indices'].reshape(-1), kw['state'].shape[0], kw['actual_seq_lengths'])
        return state_call(owner,path,'ascend.gdn_recurrent',inputs,lambda:native(*args,**kw),
                          lambda out:(out, initial()))
    return observed


def chunk(owner, path, module, namespace, native):
    @wraps(native)
    def observed(*args, **kw):
        def inputs():
            if kw['head_first'] or not kw['output_final_state']:
                raise ValueError('GDN prefill 需要 token-major 以及实际递归终态')
            meta = namespace['get_forward_context']().attn_metadata[module.prefix]
            return (*(kw[k][0] for k in ('q','k','v','g','beta')), kw['initial_state'].transpose(-1,-2),
                    kw['k'].shape[-1]**-.5, kw['use_qk_l2norm_in_kernel'],
                    meta.non_spec_state_indices_tensor.reshape(-1), module.kv_cache[1].shape[0],kw['cu_seqlens'],str(module.kv_cache[1].dtype).removeprefix('torch.'))
        binding = owner.binding()
        if binding is None:
            return native(*args,**kw)
        try:
            args_for_cpu = inputs()
            owner.event(binding,path,'input',args=args_for_cpu,kwargs={},operator='ascend.gdn_chunk')
        except (ValueError,TypeError,KeyError,RuntimeError) as error:
            binding['errors'].append({'module_path':path,'reason':str(error)})
            return native(*args,**kw)
        result = native(*args,**kw)
        binding.setdefault('chunk_outputs',{})[path] = (result, args_for_cpu[-4])
        return result
    return observed


def gdn(owner, module, path):
    from .conv_route import install as observe_conv_updates
    if not getattr(owner, 'eager', False):
        observe_conv_updates(owner)
    method = '_forward_core'
    namespace = getattr(module,method).__func__.__globals__
    torch = namespace['torch']
    ops = torch.ops._C_ascend
    conv_path, ssm_path = path+'.conv_state',path+'.ssm_state'
    owner.expected.update((conv_path, ssm_path))
    replacements = {
        'npu_causal_conv1d_custom':convolution(owner,conv_path,module,namespace,ops.npu_causal_conv1d_custom),
        'npu_recurrent_gated_delta_rule':recurrent(owner,ssm_path,ops.npu_recurrent_gated_delta_rule)}
    bind_method(owner.scopes,module,method,'torch',Names(torch,ops=Names(torch.ops,_C_ascend=Names(ops,**replacements))))
    bind_method(owner.scopes,module,method,'chunk_gated_delta_rule',chunk(owner,ssm_path,module,namespace,namespace['chunk_gated_delta_rule']))

    original = module._forward_core
    @wraps(original)
    def writeback(*args,**kwargs):
        result = original(*args,**kwargs)
        binding = owner.binding()
        saved = binding.get('chunk_outputs',{}).pop(ssm_path,None) if binding else None
        if saved:
            output,rows = saved
            final = output[1].transpose(-1,-2)
            cache = module.kv_cache[1]
            owner.event(binding,ssm_path,'output',output=(output[0][0],final.to(cache.dtype),selected(cache,rows)))
        return result
    replace_method(owner.scopes,module,method,writeback)


def install(owner, modules, architecture):
    for layer in architecture['layers']:
        for target in layer['states']:
            path = target['module']
            try:
                module = modules[path]
                validate_backend(module, target['kind'], mode='eager' if getattr(owner, 'eager', False) else 'aclgraph')
                {'attention':attention,'gdn':gdn}[target['kind']](owner,module,path)
            except (KeyError, ImportError, AttributeError, ValueError, OSError) as exc:
                owner.static_gaps.append({'module_path':path,'rank':owner.rank,'reason':str(exc)})
