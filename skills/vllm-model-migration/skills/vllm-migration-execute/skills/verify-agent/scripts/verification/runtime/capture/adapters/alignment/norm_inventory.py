"""只为完整隐藏维的标准文本 RMSNorm 登记实际经过的逐 rank 槽位。"""

NORM_CLASSES = {
    ('vllm.model_executor.layers.layernorm', 'RMSNorm'),
    ('vllm_ascend.ops.layernorm', 'AscendRMSNorm'),
}


def hidden_width(model):
    config = getattr(model, 'config', None)
    if config is None:
        config = getattr(getattr(getattr(model, 'vllm_config', None), 'model_config', None), 'hf_text_config', None)
    return getattr(getattr(config, 'text_config', config), 'hidden_size', None)


def standard_norm(path, module):
    cls = type(module)
    return ((cls.__module__, cls.__name__) in NORM_CLASSES and
            path.rsplit('.', 1)[-1] in ('norm','input_layernorm','post_attention_layernorm',
                                        'pre_feedforward_layernorm','post_feedforward_layernorm'))


def validate_width(module, x, width):
    if type(width) is not int or x.ndim != 2 or x.shape[-1] != width:
        raise ValueError('RMSNorm 输入缺少模型完整隐藏维')
    validate_weight(module, width)


def validate_weight(module, width):
    if getattr(module, 'variance_size_override', None) not in (None, width) or getattr(module, 'bias', None) is not None:
        raise ValueError('带额外方差范围或偏置的 RMSNorm 需要显式复核')
    if tuple(module.get_parameter('weight').shape) != (width,):
        raise ValueError('RMSNorm 的可学习权重与完整隐藏维不同')


NORM_SLOTS = {('input_args',0), ('input_args',1), ('input_kwargs','x'), ('input_kwargs','residual'),
              ('parameters','weight'), ('output',0), ('output',1)}


def norm_partition(module, path, value, width):
    if path not in NORM_SLOTS:
        return None
    if path == ('parameters','weight'):
        validate_weight(module, width)
    else:
        validate_width(module, value, width)
    return {'kind':'replicated'}


def norm_call(path, occurrence, module, args, output, width):
    x = args[0]
    validate_width(module, x, width)
    residual = len(args) > 1 and args[1] is not None
    values = [('x','input',['input_args',0],x)]
    if residual:
        values.append(('residual','input',['input_args',1],args[1]))
    values.append(('w','weight',['parameters','weight'],None))
    outputs = output if isinstance(output,tuple) else (output,)
    if len(outputs) != (2 if residual else 1):
        raise ValueError('RMSNorm 的残差与输出签名不同')
    values.append(('y','output',['output',0],outputs[0]))
    if residual:
        values.append(('residual_out','output',['output',1],outputs[1]))
    if any(tuple(value.shape) != tuple(x.shape) for _,_,_,value in values if value is not None):
        raise ValueError('RMSNorm 实际张量形状不能对应完整隐藏行')
    slots = [{'id':key, 'role':role, 'path':selection, 'partition':{'kind':'replicated'}}
             for key,role,selection,_ in values]
    owner,_,name = path.rpartition('.')
    return {'id':path if occurrence == 0 else f'{path}#{occurrence}', 'kind':'module',
            'occurrence':occurrence, 'owner':owner, 'name':name, 'slots':slots}
