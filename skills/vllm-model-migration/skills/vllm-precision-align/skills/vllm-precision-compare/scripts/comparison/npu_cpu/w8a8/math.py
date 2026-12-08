"""Integer and scale arithmetic for the supported Ascend W8A8 signatures."""


def floating(tensor, torch, name):
    if tensor.dtype not in (torch.bfloat16, torch.float32) or not torch.isfinite(tensor).all():
        raise ValueError(f'W8A8 {name} 须为有限 BF16 或 FP32')
    return tensor.double()


def positive(tensor, torch, name):
    value = floating(tensor, torch, name)
    if not (value > 0).all():
        raise ValueError(f'W8A8 {name} 须为正 scale')
    return value


def quantize_dynamic(x, scale, torch):
    observed = floating(scale, torch, '逐 token scale')
    maximum = x.abs().amax(dim=1)
    if scale.shape != maximum.shape or not torch.where(maximum > 0, observed > 0, observed >= 0).all():
        raise ValueError('W8A8 逐 token scale 与有效激活行不符')
    reference = (maximum / 127).to(scale.dtype)
    divisor = torch.where(maximum > 0, reference.double(), 1.)
    # Ascend 算子以 FP32 商进行舍入。
    encoded = (x.float() / divisor.float()[:, None]).round().clamp(-127, 127).to(torch.int8)
    # 全零行只要求整数码为零，后端可记录有限的零值或非零安全乘数。
    reference = torch.where(maximum > 0, reference, scale)
    return encoded, reference


def quantize_static(x, state, torch):
    scalar = positive(state['input_scale'], torch, '静态 input_scale')
    reciprocal = positive(state['reciprocal'], torch, '静态 reciprocal scale')
    offset = floating(state['zero_point'], torch, '静态 zero point')
    width = x.size(1)
    for name, value in (('input_scale', scalar), ('reciprocal', reciprocal), ('zero_point', offset)):
        if value.ndim > 1 or value.numel() not in (1, width) or not (value == value.flatten()[0]).all():
            raise ValueError(f'W8A8 {name} 须为本次调用的逐张量值')
    if offset.count_nonzero():
        raise ValueError('W8A8 首版需要对称静态零点')
    encoded = (x.float() * reciprocal.float()).round().clamp(-128, 127).to(torch.int8)
    return encoded, (1 / scalar).expand_as(reciprocal).to(state['reciprocal'].dtype)


def validate_matmul(codes, weight, scale, bias, torch):
    if codes.dtype != torch.int8 or weight.dtype != torch.int8 or weight.ndim != 2:
        raise ValueError('W8A8 GEMM 需要可核验的 INT8 操作数')
    if codes.ndim != 2 or not all(codes.shape) or weight.size(0) != codes.size(1):
        raise ValueError('W8A8 逻辑权重需要使用 GEMM 的 [K, N] 布局')
    if weight.size(0) * 16384 >= 2 ** 53:
        raise ValueError('W8A8 整数点积超出 CPU FP64 精确整数范围')
    if scale.shape != (weight.size(1),):
        raise ValueError('W8A8 GEMM 需要逐输出通道 scale')
    if bias is not None and bias.shape != scale.shape:
        raise ValueError('W8A8 bias 与输出通道不一致')


def matmul(codes, weight, scale, token_scale, bias, torch):
    validate_matmul(codes, weight, scale, bias, torch)
    rhs = weight.double()
    out = []
    for start in range(0, codes.size(0), 64):
        section = slice(start, start + 64)
        sums = codes[section].double() @ rhs
        if bias is not None and bias.dtype == torch.int32:
            sums += bias
        if ((sums < -(2 ** 31)) | (sums >= 2 ** 31)).any():
            raise ValueError('W8A8 整数点积或整数 bias 超出 INT32 范围')
        y = sums * scale
        if token_scale is not None:
            y *= token_scale[section, None]
        if bias is not None and bias.dtype != torch.int32:
            y += floating(bias, torch, 'bias')
        out.append(y.to(torch.bfloat16))
    return torch.cat(out)
