"""从加载后的真实模型提取量化实现与本地存储元数据。"""
import fnmatch

from .scope import covers, declared_roots, scheme_status


def typename(value):
    cls = type(value)
    return cls.__module__ + '.' + cls.__qualname__


def storage(layer):
    result = {}
    for getter in (layer.named_parameters, layer.named_buffers):
        for name, tensor in getter(recurse=False):
            result[name] = str(tensor.dtype)
    return result


def packed_formats(path, declared, model):
    names = [path]
    parent, _, leaf = path.rpartition('.')
    for part in getattr(model, 'packed_modules_mapping', {}).get(leaf, []):
        names.append('.'.join(filter(None, (parent, part))))
    return {name:declared[name] for name in names if name in declared}


def skipped(path, info):
    for config in info.get('configs', {}).values():
        for field in ('modules_to_not_convert', 'ignored_layers', 'ignore', 'exclude_modules'):
            patterns = config.get(field) or []
            if isinstance(patterns, list) and any(fnmatch.fnmatchcase(path, p) or path.endswith('.'+p)
                                                   for p in patterns if isinstance(p, str)):
                return True
    return False


def quant_storage(values):
    return any(v.startswith(('torch.float8', 'torch.int', 'torch.uint', 'torch.qint', 'torch.quint'))
               for k,v in values.items() if 'weight' in k and not any(s in k for s in ('scale', 'zero', 'offset')))


def storage_status(expected, floating, ignored, values, method):
    if expected and floating or ignored and not floating and quant_storage(values):
        return 'mismatch'
    if floating or ignored:
        return 'float'
    if quant_storage(values) and callable(getattr(method, 'apply', None)):
        return 'quantized'
    return 'unobserved'


def layer_record(path, layer, model, info):
    method = getattr(layer, 'quant_method', None)
    if method is None:
        return None
    formats = packed_formats(path, info['layers'], model)
    floating = 'Unquantized' in type(method).__name__
    values = storage(layer)
    expected = set(formats.values()) - {'FLOAT'}
    ignored = skipped(path, info) or set(formats.values()) == {'FLOAT'}
    status = storage_status(expected, floating, ignored, values, method)
    scheme = getattr(method, 'quant_method', None) or getattr(method, 'scheme', None)
    scheme = scheme or getattr(layer, 'scheme', None)
    if info['layers'] and status == 'quantized':
        status = scheme_status(scheme, expected) if expected else 'unobserved'
    return {'path':path, 'method':typename(method), 'scheme':typename(scheme) if scheme else None,
            'storage':values, 'formats':formats, 'declared_float':ignored, 'status':status}


def inspect(runner, info, selected):
    config = getattr(runner.vllm_config, 'quant_config', None)
    effective = config.get_name() if callable(getattr(config, 'get_name', None)) else None
    model = runner.get_model()
    layers = {}
    methods = {}
    modules = dict(model.named_modules())
    roots = declared_roots(runner.model_config, modules, info)
    for path, layer in modules.items():
        if not covers(roots, path):
            continue
        row = layer_record(path, layer, model, info)
        if row:
            choice, prefix = selected.get(id(layer), (None, None))
            row['selected_prefix'] = prefix
            if row['status'] == 'quantized' and choice is not layer.quant_method:
                row['status'] = 'unobserved'
            layers[path] = row
            if row['status'] == 'quantized':
                methods[path] = layer.quant_method
    return {'resolved':effective, 'implementation':typename(config), 'layers':layers,
            'disabled':config is None and getattr(runner.model_config, 'quantization', 'unknown') is None,
            'dtype':str(runner.model_config.dtype).removeprefix('torch.')}, methods
