"""将子配置绑定到运行模型中实际持有该配置对象的模块。"""
import sys


def declared_roots(model_config, modules, info):
    if info['layers'] or 'config.json:quantization_config' in info['sources']:
        return {''}
    roots = set()
    for field in info['configs']:
        config = getattr(model_config, 'hf_config', None)
        for part in field.removeprefix('config.json:').split('.')[:-1]:
            config = getattr(config, part, None)
        if config is not None:
            roots.update(path for path, module in modules.items() if getattr(module, 'config', None) is config)
    return roots


def covers(roots, path):
    return any(not root or path == root or path.startswith(root + '.') for root in roots)


def scheme_status(scheme, formats):
    """按本镜像的注册表比对逐权重格式。缺少注册材料时保留未观测。"""
    registry = sys.modules.get('vllm_ascend.quantization.methods')
    lookup = getattr(registry, 'get_scheme_class', None)
    if scheme is None or not callable(lookup):
        return 'unobserved'
    for fmt in formats:
        classes = [lookup(fmt, kind) for kind in ('linear', 'moe', 'attention')]
        registered = tuple(cls for cls in classes if isinstance(cls, type))
        if not registered:
            return 'unobserved'
        if not isinstance(scheme, registered):
            return 'mismatch'
    return 'quantized'
