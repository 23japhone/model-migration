"""Identify the symmetric compressed-tensors W8A8 Dense deployment recipe."""

METHOD = 'compressed-tensors'
MODES = ('static', 'dynamic')
CUDA_SCHEME = ('vllm.model_executor.layers.quantization.compressed_tensors.schemes.'
               'compressed_tensors_w8a8_int8.CompressedTensorsW8A8Int8')


def config_mode(config):
    if not isinstance(config, dict) or (config.get('quant_method'), config.get('format')) != (METHOD, 'int-quantized'):
        return None
    if config.get('kv_cache_scheme') is not None:
        return None
    groups = config.get('config_groups')
    if not isinstance(groups, dict) or not groups:
        return None
    modes = {group_mode(group) for group in groups.values()}
    return next(iter(modes)) if len(modes) == 1 else None


def group_mode(group):
    if not isinstance(group, dict) or group.get('targets') != ['Linear'] or group.get('output_activations') is not None:
        return None
    weight, activation = group.get('weights'), group.get('input_activations')
    if not all(isinstance(spec, dict) and spec.get('num_bits') == 8
               and spec.get('type') == 'int' and spec.get('symmetric') is True for spec in (weight, activation)):
        return None
    if (weight.get('strategy'), weight.get('dynamic', False)) != ('channel', False):
        return None
    if activation.get('dynamic') is True and activation.get('strategy') == 'token':
        return 'dynamic'
    if activation.get('dynamic', False) is False and activation.get('strategy') == 'tensor':
        return 'static'
    return None


def deployed_mode(model):
    declaration = model.get('quantization') or {}
    if declaration.get('method') != METHOD:
        return None
    modes = {config_mode(config) for config in declaration.get('configs', {}).values()}
    return next(iter(modes)) if len(modes) == 1 else None
