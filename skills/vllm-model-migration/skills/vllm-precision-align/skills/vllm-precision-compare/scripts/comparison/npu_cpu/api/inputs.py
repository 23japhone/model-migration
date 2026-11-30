"""按原生 msProbe 真实数据读取规则，逐前向核验调用与实参文件。"""
import hashlib
from pathlib import Path
import re

from ...evidence import bound, path_of

API = re.compile(r'[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+\.[0-9]+\.forward', re.ASCII)
TENSORS = {'torch.Tensor', 'torch.nn.parameter.Parameter'}


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def checked_ref(ref):
    path = path_of(ref['path'])
    if not path.is_file() or digest(path) != ref['sha256']:
        raise ValueError('实物文件缺失或摘要不符：' + path.name)
    return path


def input_names(arg):
    if arg is None:
        return
    if isinstance(arg, list):
        for element in arg:
            yield from input_names(element)
        return
    if not isinstance(arg, dict) or not isinstance(arg.get('type'), str):
        raise ValueError('原生实参缺少类型')
    name = arg.get('datapath', arg.get('data_name'))
    if arg['type'] in TENSORS:
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix not in ('.pt', '.npy'):
            raise ValueError('真实张量缺少受支持的原生文件名')
        yield name
    elif name or 'value' not in arg and arg['type'] != 'ellipsis':
        raise ValueError('原生参数类型未支持或缺少实值')


def file_index(refs, root):
    indexed = {}
    for item in refs:
        path = Path(item['path'])
        if not path.is_absolute() or path.parent != root or path.name in indexed:
            raise ValueError('原生张量清单目录不符或重名')
        indexed[path.name] = item
    return indexed


def output_files(node):
    if isinstance(node, list):
        for item in node:
            yield from output_files(item)
    elif isinstance(node, dict):
        name = node.get('datapath', node.get('data_name'))
        if name is not None:
            yield name
        else:
            for item in node.values():
                yield from output_files(item)


def input_refs(record, indexed, verified):
    args, kwargs = record['input_args'], record['input_kwargs']
    if not isinstance(args, list) or not isinstance(kwargs, dict) or not isinstance(record['output'], list):
        raise ValueError('缺少原生输入或输出字段')
    names = set(input_names(args)) | set(input_names(list(kwargs.values())))
    for name in sorted((names | set(output_files(record['output']))) - verified):
        if name not in indexed:
            raise ValueError('缺少原生张量文件引用：' + name)
        checked_ref(indexed[name])
        verified.add(name)
    return names


def load(module):
    dump = bound(module['dump_json']).value
    if (str(dump.get('framework')).lower() not in ('pytorch', 'pt') or dump.get('task') != 'tensor'
            or not dump.get('dump_data_dir') or dump.get('level') not in ('L1', 'mix')):
        raise ValueError('仅接受 PyTorch L1 真实张量 dump')
    data, names = dump['data'], module['api_names']
    if not isinstance(names, list) or not names or len(set(names)) != len(names) or set(names) != set(data):
        raise ValueError('原生 API 调用清单不唯一或与 dump 不符')
    root = path_of(module['dump_json']['path']).parent / 'dump_tensor_data'
    indexed = file_index(module['dump_files'], root)
    selected, used, verified, gaps = {}, set(), set(), {}
    for name in names:
        try:
            if not API.fullmatch(name):
                raise ValueError('原生前向名称无效')
            used.update(input_refs(data[name], indexed, verified))
            selected[name] = data[name]
        except (KeyError, OSError, TypeError, ValueError) as error:
            gaps[name] = str(error)
    return {**dump, 'data': selected}, [indexed[n] for n in sorted(used)], gaps
