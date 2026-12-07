"""量化模型原始声明、作用范围与部署参数的一致性契约。"""
from pathlib import Path
import hashlib


SIDECAR = 'quant_model_description.json'
FLOAT_DTYPES = {'bf16': 'bfloat16', 'bfloat16': 'bfloat16', 'float16': 'float16', 'float32': 'float32'}


def configured(config, path=''):
    for name, value in config.items():
        field = path + name
        if name == 'quantization_config' and value is not None:
            method = value.get('quant_method') if isinstance(value, dict) else None
            if not isinstance(method, str) or not method.strip():
                raise ValueError('无效的量化声明 config.json:' + field)
            yield 'config.json:' + field, method, value
        elif isinstance(value, dict):
            yield from configured(value, field + '.')


def described_layers(description):
    if not isinstance(description, dict):
        raise ValueError('量化描述文件必须为 JSON 对象')
    layers = {k.removesuffix('.weight'):v for k,v in description.items() if k.endswith('.weight')}
    if not layers or any(not isinstance(v, str) or not v.strip() for v in layers.values()):
        raise ValueError('量化描述文件缺少有效的逐权重格式')
    return layers


def declaration(config, description=None):
    entries = list(configured(config))
    layers = {} if description is None else described_layers(description)
    if any(value != 'FLOAT' for value in layers.values()):
        entries.append((SIDECAR, 'ascend', {}))
    if not entries:
        return None
    methods = {method for _, method, _ in entries}
    if len(methods) != 1 or layers and all(value == 'FLOAT' for value in layers.values()):
        raise ValueError('量化声明冲突：' + str([(path, method) for path, method, _ in entries]))
    return {'method': methods.pop(), 'sources': [path for path, _, _ in entries], 'layers': layers,
            'configs': {path: value for path, _, value in entries if value}}


def from_files(config, root, files=None):
    path = Path(root) / SIDECAR
    if not path.exists() and (files is None or SIDECAR not in files):
        return declaration(config)
    from model_cache import checked
    data = checked(Path(root), SIDECAR).read_bytes()
    if files is not None and files.get(SIDECAR) != hashlib.sha256(data).hexdigest():
        raise ValueError('量化描述文件与固定资产身份不一致')
    from coordination.runtime.sources import parse
    return declaration(config, parse(data))


def from_asset(asset):
    config = asset.get('metadata', {}).get('config', {})
    files = {row['path']:row['sha256'] for row in asset.get('files', [])}
    if SIDECAR in files:
        return from_files(config, asset['path'], files)
    return declaration(config)


def launch_options(info, options):
    result = dict(options)
    explicit = [v for k, v in options.items() if k in ('quantization', 'q')]
    if explicit and (not info or explicit != [info['method']]):
        raise ValueError('启动参数与模型量化声明冲突')
    if explicit:
        result.pop('q', None)
        result['quantization'] = explicit[0]
    elif info and SIDECAR in info['sources']:
        result['quantization'] = info['method']
    return result


def check_command(info, command):
    values = []
    for index, argument in enumerate(command):
        key, equal, value = argument.partition('=')
        if key in ('--quantization', '-q', '--q'):
            values.append(value if equal else next(iter(command[index+1:index+2]), ''))
    if values and (not info or values != [info['method']]):
        raise ValueError('启动 argv 与量化声明冲突')


def compute_dtype(command):
    values = []
    for i, arg in enumerate(command):
        key, equal, value = arg.partition('=')
        if key == '--dtype':
            values.append(value if equal else next(iter(command[i+1:i+2]), ''))
    if len(values) != 1 or values[0] not in FLOAT_DTYPES:
        raise ValueError('量化部署需要唯一且明确的计算 dtype')
    return FLOAT_DTYPES[values[0]]


def graph_dtype(dtype, quantized):
    return dtype in (FLOAT_DTYPES if quantized else ('bf16', 'bfloat16'))
