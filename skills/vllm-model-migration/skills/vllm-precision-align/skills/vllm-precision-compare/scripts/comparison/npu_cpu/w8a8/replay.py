"""Verify effective operator operands and compare the W8A8 boundaries."""
from ..l0_data import arguments, load
from ..l0_slots import conclusion, slots
from .math import floating, matmul, positive, quantize_dynamic, quantize_static


FORMAT = 'w8a8-linear-call-v1'
KIND = 'w8a8.linear'
OPERATORS = {'static':'vllm.quantize.default', 'dynamic':'npu.npu_dynamic_quant.default'}
GEMM = 'npu.npu_quant_matmul.default'


def read_call(row):
    call = row['w8a8']
    if call.get('issue'):
        raise ValueError(call['issue'])
    mode = call.get('mode')
    if call.get('format') != FORMAT or mode not in OPERATORS:
        raise ValueError('缺少已声明的 W8A8 Linear 证据版本及配方')
    quant, gemm = call['quantize'], call['matmul']
    if (quant['operator'], gemm['operator']) != (OPERATORS[mode], GEMM):
        raise ValueError('W8A8 量化与 GEMM API 不符合已支持配方')
    if (gemm['weight_layout'] not in ('ND', 'FRACTAL_NZ') or gemm['output_dtype'] != 'bfloat16'
            or gemm['output']['dtype'] != gemm['output_dtype']):
        raise ValueError('W8A8 需要已核验的逻辑权重布局及 BF16 输出')
    return mode, quant, gemm


def checked_link(left, right, torch, name):
    one, two = (load(value, torch).tensor for value in (left, right))
    if one.dtype != two.dtype or one.shape != two.shape or left['value_sha256'] != right['value_sha256']:
        raise ValueError(f'W8A8 量化输出和 GEMM 的 {name} 并非同一实测值')
    return two


def quant_reference(row, mode, quant, torch, tp=None):
    args, kw = arguments(row, torch)
    original = args[0] if args else kw.get('input', kw.get('input_'))
    if tp is not None and torch.is_tensor(original):
        from .parallel import input_shard
        original = input_shard(original, tp)
    x = load(quant['input'], torch).tensor
    if not torch.is_tensor(original) or original.dtype != x.dtype or not torch.equal(original, x):
        raise ValueError('W8A8 量化 API 输入与模块输入不一致')
    if x.dtype != torch.bfloat16 or x.ndim != 2 or not all(x.shape):
        raise ValueError('W8A8 首版要求二维 BF16 Dense 有效激活')
    x = floating(x, torch, 'X')
    if mode == 'dynamic':
        codes, scale = quantize_dynamic(x, load(quant['token_scale'], torch).tensor, torch)
        return codes, ('token_scale', scale)
    state = {key: load(quant[key], torch).tensor for key in ('input_scale','reciprocal','zero_point')}
    codes, inverse = quantize_static(x, state, torch)
    return codes, ('reciprocal', inverse)


def scales(mode, quant, gemm, torch):
    deq = load(gemm['deq_scale'], torch).tensor
    weight = load(gemm['weight_scale'], torch).tensor
    factor = positive(deq, torch, 'GEMM deq_scale')
    if positive(weight, torch, 'weight_scale').shape != factor.shape:
        raise ValueError('W8A8 权重 scale 与 GEMM scale 的通道布局不同')
    if mode == 'dynamic':
        if gemm['deq_scale']['value_sha256'] != gemm['weight_scale']['value_sha256']:
            raise ValueError('W8A8 动态 GEMM scale 与逐通道权重 scale 不一致')
        per_token = checked_link(quant['token_scale'], gemm['token_scale'], torch, '逐 token scale')
        return factor, per_token.double(), []
    sx = load(quant['input_scale'], torch).tensor.flatten()[0]
    return factor, None, [(gemm['deq_scale'], (weight.double() * sx).to(deq.dtype), 'deq_scale')]


def operation_checks(row, thresholds, torch, *, tp=None):
    mode, quant, gemm = read_call(row)
    codes, (scale_key, expected_scale) = quant_reference(row, mode, quant, torch, tp)
    q_checks = [(quant['output'], codes, 'activation_codes'), (quant[scale_key], expected_scale, scale_key)]
    actual = checked_link(quant['output'], gemm['input'], torch, '激活码')
    weight = load(gemm['weight'], torch).tensor
    bias = load(gemm['bias'], torch).tensor if gemm['bias'] is not None else None
    factor, token, mm_checks = scales(mode, quant, gemm, torch)
    y = matmul(actual, weight, factor, token, bias, torch)
    mm_checks.append((gemm['output'], y, 'output'))
    checks = [evaluate(boundary, entries, thresholds, torch) for boundary, entries in
              (('quantize', q_checks), ('gemm', mm_checks))]
    return checks, y


def evaluate(boundary, entries, thresholds, torch):
    return [slot for actual, expected, name in entries
            for slot in slots(actual, expected, ['w8a8', boundary, name], thresholds, torch)]


def observed_apis(row, thresholds, torch, *, tp=None):
    if row['w8a8'].get('graph'):
        from .graph import evaluate
        return evaluate(row,thresholds,torch,tp=tp)[0]
    checks, _ = operation_checks(row, thresholds, torch, tp=tp)
    operators = (row['w8a8']['quantize']['operator'], GEMM)
    states = {'fail':'numeric_error', 'not_evaluated':'missing_evidence', 'pass':'pass'}
    results = []
    for boundary, op, observed in zip(('quantize','gemm'), operators, checks, strict=True):
        status = next(state for state in states if any(s['result'] == state for s in observed))
        call = row['w8a8']['quantize' if boundary == 'quantize' else 'matmul']
        source = {'execution':call['execution']} if 'execution' in call else {}
        results.append({'api':op, 'kind':'npu_api', 'boundary':boundary, 'basis':'observed_w8a8_cpu',
                        'status':states[status], 'slots':observed, **source})
    return results


def compare(row, meta, size, thresholds, torch):
    if size != 1:
        raise ValueError('此 W8A8 Dense CPU 参考需要单机 TP1')
    if row['w8a8'].get('graph'):
        from .graph import compare as graph_compare
        return graph_compare(row,meta,thresholds,torch)
    checks, expected = operation_checks(row, thresholds, torch)
    output = row['output']
    if output['kind'] == 'tuple':
        value, returned_bias = output['items']
        if returned_bias is not None:
            raise ValueError('W8A8 返回独立 bias 的模块输出缺少参考')
        output = value
    all_slots = [slot for group in checks for slot in group]
    all_slots.extend(slots(output, expected, ['output'], thresholds, torch))
    return {**meta, 'result':conclusion(all_slots), 'basis':FORMAT,
            'w8a8_mode':row['w8a8']['mode'], 'slots':all_slots}
