"""Record the actual CUDA linear scheme for W8A8 prediction collection."""
from migration_contracts.w8a8 import CUDA_SCHEME, METHOD, config_mode


def profile(runner):
    config = runner.model_config
    if config.quantization != METHOD:
        return None
    mode = config_mode(getattr(config.hf_config, 'quantization_config', None))
    if mode is None:
        return None
    layers = sorted(path for path, layer in runner.get_model().named_modules() if path and uses(layer, mode))
    return {'mode':mode, 'scheme':CUDA_SCHEME, 'layers':layers}


def uses(layer, mode):
    if not callable(getattr(getattr(layer, 'quant_method', None), 'apply', None)):
        return False
    scheme = getattr(layer, 'scheme', None)
    cls = type(scheme)
    return (cls.__module__ + '.' + cls.__qualname__ == CUDA_SCHEME and getattr(scheme, 'kernel', None) is not None
            and scheme.strategy == 'channel' and scheme.input_symmetric is True
            and scheme.is_static_input_scheme is (mode == 'static'))


def merge(engines):
    """Require common settings while preserving each rank's observed layers."""
    first = engines[0]
    profiles = [engine.get('w8a8') for engine in engines]
    if len(engines) == 1 or not any(profiles):
        if any(engine != first for engine in engines):
            raise ValueError('GPU 各 rank 实际推理配置不同')
        return first
    common = {k:v for k,v in first.items() if k != 'w8a8'}
    if any({k:v for k,v in engine.items() if k != 'w8a8'} != common for engine in engines):
        raise ValueError('GPU 各 rank 实际推理配置不同')
    return {**common, 'w8a8':merge_profiles(profiles)}


def merge_profiles(profiles):
    if any(not isinstance(profile, dict) for profile in profiles):
        raise ValueError('GPU W8A8 配方缺少实际 rank 记录')
    configs = [{k:v for k,v in profile.items() if k != 'layers'} for profile in profiles]
    if any(item != configs[0] for item in configs):
        raise ValueError('GPU 各 rank 的 W8A8 模型或配方不同')
    layers = [profile['layers'] for profile in profiles]
    return {**configs[0], 'layers':sorted({path for rank in layers for path in rank}), 'rank_layers':layers}
