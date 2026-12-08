"""Compare W8A8 graph operands independently at their observed boundaries."""
import math

from ..l0_data import DATA_ERRORS, arguments, load
from ..l0_slots import conclusion, slots
from . import replay
from .math import floating, matmul, positive, quantize_dynamic

FUSED = {'static':'npu.npu_add_rms_norm_quant.default',
         'dynamic':'npu.npu_add_rms_norm_dynamic_quant.default'}


def tensor(node, torch):
    return load(node, torch).tensor


def norm(quant, torch):
    """The fused ABI adds the residual and quantizes the RMS-normalized result."""
    left,right,gamma = (tensor(quant[key],torch) for key in ('input','residual','gamma'))
    epsilon = float(quant['epsilon'])
    if not math.isfinite(epsilon) or epsilon <= 0 or left.dtype != torch.bfloat16 or left.shape != right.shape:
        raise ValueError('融合量化的 BF16 输入、残差或 epsilon 无效')
    if right.dtype != left.dtype or left.ndim != 2 or gamma.shape != (left.shape[-1],):
        raise ValueError('融合量化需要二维有效行和末维 gamma')
    full = floating(left,torch,'融合输入').float() + floating(right,torch,'融合残差').float()
    y = full * torch.rsqrt(full.square().mean(-1,keepdim=True)+epsilon) * floating(gamma,torch,'gamma').float()
    if quant['beta'] is not None:
        beta = floating(tensor(quant['beta'],torch),torch,'beta')
        if beta.shape != gamma.shape:
            raise ValueError('融合量化的 beta 与 gamma 形状不同')
        y = y + beta.float()
    return y.to(left.dtype), full.to(left.dtype)


def fused_reference(quant, mode, torch):
    x, residual = norm(quant,torch)
    entries = [(quant['residual_output'],residual,'residual_output')]
    if mode == 'dynamic':
        codes,scale = quantize_dynamic(x.double(),tensor(quant['token_scale'],torch),torch)
        entries.append((quant['token_scale'],scale,'token_scale'))
    else:
        scale = positive(tensor(quant['input_scale'],torch),torch,'融合 input_scale').flatten()
        zero = tensor(quant['zero_point'],torch)
        if scale.numel() not in (1,x.size(1)) or not (scale == scale[0]).all() or zero.count_nonzero():
            raise ValueError('静态融合量化需使用对称逐张量 scale')
        codes = (x.float()/scale.float()).round().clamp(-128,127).to(torch.int8)
    entries.append((quant['output'],codes,'activation_codes'))
    return entries


def missing(boundary, reason):
    return {'slot':['w8a8',boundary],'result':'not_evaluated','reason':str(reason)}


def quant_checks(row, mode, quant, gemm, thresholds, torch, tp):
    boundary = 'quantize'
    try:
        if not quant:
            raise ValueError(row['w8a8'].get('quantize_issue','原图量化边界缺失'))
        operator = quant['operator']
        if operator == FUSED[mode]:
            boundary = 'fused_quantize'
            entries = fused_reference(quant,mode,torch)
        elif operator == replay.OPERATORS[mode]:
            codes,(scale_key,scale) = replay.quant_reference(row,mode,quant,torch,tp)
            entries = [(quant['output'],codes,'activation_codes'),(quant[scale_key],scale,scale_key)]
        else:
            raise ValueError('实际图量化 API 与冻结配方不符')
        checks = replay.evaluate(boundary,entries,thresholds,torch)
    except DATA_ERRORS as error:
        return boundary,[missing(boundary,error)]
    try:
        replay.checked_link(quant['output'],gemm['input'],torch,'图 GEMM 激活码')
        if mode == 'dynamic':
            replay.checked_link(quant['token_scale'],gemm['token_scale'],torch,'图 GEMM 逐 token scale')
    except DATA_ERRORS as error:
        checks.append(missing('operand_link',error))
    return boundary,checks


def gemm_checks(mode, quant, gemm, thresholds, torch, tp):
    if (gemm['operator'],gemm['output_dtype'],gemm['output']['dtype']) != (replay.GEMM,'bfloat16','bfloat16'):
        raise ValueError('图 W8A8 GEMM 需要已核验的 BF16 输出')
    if gemm['weight_layout'] not in ('ND','FRACTAL_NZ'):
        raise ValueError('图 W8A8 GEMM 逻辑权重布局未经核验')
    weight_scale = tensor(gemm['weight_scale'],torch)
    factor = positive(tensor(gemm['deq_scale'],torch),torch,'图 GEMM scale')
    if weight_scale.shape != factor.shape:
        raise ValueError('图 GEMM scale 与权重通道不匹配')
    token = None if mode == 'static' else floating(tensor(gemm['token_scale'],torch),torch,'图 GEMM 逐 token scale')
    codes,weight = (tensor(gemm[k],torch) for k in ('input','weight'))
    if tp is not None:
        start,end = tp['input_partition']
        if codes.shape[-1] != end-start:
            raise ValueError('图 GEMM 的实际 K 维与 TP 分片不符')
        from .parallel import output_width
        if weight.shape[-1] != output_width(tp):
            raise ValueError('图 GEMM 的实际 N 维与 TP 分片不符')
    if token is not None and token.shape != (codes.size(0),):
        raise ValueError('图 GEMM 逐 token scale 与有效行不同')
    bias = tensor(gemm['bias'],torch) if gemm['bias'] is not None else None
    result = matmul(codes,weight,factor,token,bias,torch)
    entries = [(gemm['output'],result,'output')]
    if mode == 'dynamic':
        entries.append((gemm['deq_scale'],weight_scale,'deq_scale'))
    elif quant and 'input_scale' in quant:
        scale = tensor(quant['input_scale'],torch).flatten()[0]
        entries.append((gemm['deq_scale'],(weight_scale.double()*scale).to(tensor(gemm['deq_scale'],torch).dtype),'deq_scale'))
    return replay.evaluate('gemm',entries,thresholds,torch),result


def report(entry, boundary, checks):
    status = {'pass':'pass','fail':'numeric_error','not_evaluated':'missing_evidence'}[conclusion(checks)]
    fused = boundary == 'fused_quantize'
    coverage = {'unobserved_intermediates':['rms_norm_output']} if fused else {}
    return {'api':entry.get('operator','W8A8'),'kind':'backend_boundary' if fused else 'npu_api',
            'boundary':boundary,'basis':'observed_w8a8_cpu','execution':entry.get('execution'),
            'status':status,'slots':checks, **coverage}


def evaluate(row, thresholds, torch, *, tp=None):
    call = row['w8a8']
    if call.get('issue') or call.get('format') != replay.FORMAT or call.get('mode') not in replay.OPERATORS:
        raise ValueError(call.get('issue','W8A8 图调用缺少已知证据格式或配方'))
    arguments(row,torch)
    mode,quant,gemm = call['mode'],call.get('quantize',{}),call.get('matmul',{})
    boundary,checks = quant_checks(row,mode,quant,gemm,thresholds,torch,tp)
    result = None
    try:
        mm,result = gemm_checks(mode,quant,gemm,thresholds,torch,tp)
        if tp is not None:
            from .parallel import module_bias
            module_bias(call,tp,torch)
    except DATA_ERRORS as error:
        mm = [missing('gemm',error)]
        result = None
    return [report(quant,boundary,checks),report(gemm,'gemm',mm)],result


def compare(row, meta, thresholds, torch):
    apis,value = evaluate(row,thresholds,torch)
    checks = [slot for api in apis for slot in api['slots']]
    if value is not None:
        output = row['output']
        if output.get('kind') == 'tuple':
            bias = row['w8a8'].get('returned_bias')
            value = (value,tensor(bias,torch) if bias else None)
        checks.extend(slots(output,value,['output'],thresholds,torch))
    unobserved = [name for api in apis for name in api.get('unobserved_intermediates', [])]
    return {**meta,'result':conclusion(checks),'basis':replay.FORMAT,
            'w8a8_mode':row['w8a8']['mode'],'slots':checks,'unobserved_intermediates':unobserved}
