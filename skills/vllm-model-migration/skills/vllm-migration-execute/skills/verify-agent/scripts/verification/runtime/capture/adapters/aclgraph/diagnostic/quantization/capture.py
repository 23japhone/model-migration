"""Record actual quantized dispatcher operands, including ops outside a module's graph segment."""
from ....diagnostic.w8a8 import OPS as LINEAR, arguments, weight_layout

FUSED = {'npu.npu_add_rms_norm_quant.default':'static',
         'npu.npu_add_rms_norm_dynamic_quant.default':'dynamic'}
OPERATORS = LINEAR.keys() | FUSED.keys()
ERRORS = (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError)


def storage(value):
    if value is None or not callable(getattr(value, 'data_ptr', None)):
        return None
    layout = () if value.is_contiguous() else (tuple(value.shape),tuple(value.stride()))
    return (value.data_ptr(), value.numel(), str(value.dtype), layout)


def options(named, supported):
    if any(value is not None for key,value in named.items() if key not in supported):
        raise ValueError('图 W8A8 调用含未知额外实参')


def operands(name, func, args, kwargs):
    values, supplied = arguments(func, args, kwargs)
    named = {arg.name:value for arg,value in zip(func._schema.arguments,values)}
    if name in FUSED:
        return fused_inputs(name, named, values)
    if LINEAR[name] == 'matmul':
        options(supplied, {'x1','x2','scale','pertoken_scale','bias','output_dtype'})
        return {'input':values[0],'weight':values[1],'deq_scale':values[2],
                'token_scale':named.get('pertoken_scale'),'bias':named.get('bias'),
                'dtype_arg':str(named['output_dtype']) if named.get('output_dtype') is not None else None,
                'weight_layout':weight_layout(values[1])}
    if name == 'vllm.quantize.default':
        x,scale,inverse,zero = values
        return {'input':x,'input_scale':scale,'reciprocal':inverse,'zero_point':zero}
    options(supplied, {'self','x','input','dst_type'})
    if str(named.get('dst_type')) not in ('None','torch.int8'):
        raise ValueError('图 W8A8 动态量化须使用 INT8')
    return {'input':values[0],'dtype_arg':str(named['dst_type']) if named.get('dst_type') is not None else None}


def fused_inputs(name, named, values):
    result = {'input':values[0],'residual':values[1],'gamma':values[2],
              'beta':named.get('beta'),'epsilon':float(named['epsilon'])}
    if FUSED[name] == 'static':
        if (named.get('scales2') is not None or named.get('zero_points2') is not None
                or named.get('axis',-1) != -1 or named.get('div_mode',True) is not True):
            raise ValueError('静态融合量化仅支持单路按末维除 scale')
        return {**result, 'input_scale':values[3],'zero_point':values[4]}
    if (named.get('smooth_scale1') is not None or named.get('smooth_scale2') is not None
            or str(named.get('y_dtype')) not in ('None','torch.int8')
            or named.get('output_mask') not in ([True,False], (True,False))):
        raise ValueError('动态融合量化仅支持无平滑的单路 INT8')
    return result


def outputs(name, result):
    if name in FUSED:
        return {'output':result[0],'residual_output':result[2],
                **({'token_scale':result[3]} if FUSED[name] == 'dynamic' else {})}
    if name == 'npu.npu_dynamic_quant.default':
        return dict(zip(('output','token_scale'), result, strict=True))
    return {'output':result}


def observe(owner, name, func, args, kwargs):
    binding = owner.binding()
    if binding is None:
        return func(*args, **kwargs)
    path = next((p for p in reversed(binding['stack']) if p in owner.quantized), None)
    call_id = object()
    fields = None
    try:
        fields = operands(name,func,args,kwargs)
        links = {key:storage(fields.get(key)) for key in ('input','token_scale')}
        owner.event(binding,path,'w8a8_input',operator=name,fields=fields,links=links,call_id=call_id)
    except ERRORS as error:
        binding['errors'].append({'module_path':path,'operator':name,'reason':str(error)})
    value = func(*args, **kwargs)
    if fields is not None:
        try:
            fields = outputs(name,value)
            links = {key:storage(fields.get(key)) for key in ('output','token_scale')}
            owner.event(binding,path,'w8a8_output',operator=name,fields=fields,links=links,call_id=call_id)
        except ERRORS as error:
            binding['errors'].append({'module_path':path,'operator':name,'reason':str(error)})
    return value
