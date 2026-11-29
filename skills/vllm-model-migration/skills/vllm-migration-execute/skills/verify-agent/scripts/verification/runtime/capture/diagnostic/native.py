"""为一次异常模块调用导出 msProbe 的原生 API 记录和引用的真实文件。"""
from pathlib import Path
import shutil

from ....evidence import write_json
from ..adapters.state import read
from ..tensors import file_ref


def filenames(node):
    if isinstance(node, list):
        for value in node:
            yield from filenames(value)
    elif isinstance(node, dict):
        filename = node.get('datapath',node.get('data_name'))
        if filename is not None:
            if Path(filename).name != filename or Path(filename).suffix not in ('.pt','.npy'):
                raise ValueError('msProbe 张量文件名无效')
            yield filename
        elif node.get('type') in ('torch.Tensor','torch.nn.parameter.Parameter','numpy.ndarray') or {'dtype','shape'} <= node.keys():
            raise ValueError('原始 API 张量缺少真实数据文件')
        else:
            for value in node.values():
                yield from filenames(value)


def under_module(api, parents, module):
    seen = set()
    while api and api not in seen:
        seen.add(api)
        api = parents.get(api)
        if api == module:
            return True
    return False


def copy_data(entry, native, tensors, files):
    if not {'input_args','output'} <= entry.keys():
        raise ValueError('原生记录缺少完整输入输出')
    for fname in set(filenames(entry)) - files.keys():
        src = native/'dump_tensor_data'/fname
        original = file_ref(src,native)
        dest = tensors/fname
        shutil.copyfile(src,dest)
        actual = file_ref(dest,tensors)
        if actual['sha256'] != original['sha256']:
            raise ValueError('复制期间真实 API 张量发生变化')
        files[fname] = actual


def package(row, native, destination):
    source = file_ref(native/'dump.json', native)
    hierarchy = file_ref(native/'construct.json', native)
    original, parents = read(Path(source['path'])), read(Path(hierarchy['path']))
    if (not original.get('dump_data_dir') or original.get('task') != 'tensor'
            or original.get('framework') != 'pytorch' or original.get('level') not in ('mix','L1')):
        raise ValueError('msProbe 原生回执缺少 PyTorch API 实物及对应采集模式')
    names = row['api_names']
    if not names or len(set(names)) != len(names):
        raise ValueError('异常模块没有唯一、可定位的 L1 API 调用')
    destination.mkdir(mode=0o700)
    tensors = destination / 'dump_tensor_data'
    tensors.mkdir()
    entries, files, gaps = {}, {}, []
    for name in names:
        try:
            if not name.endswith('.forward') or not under_module(name, parents, row['native_name']):
                raise ValueError('原生调用树未将该 API 绑定到失败模块本次调用')
            entry = original['data'][name]
            copy_data(entry,native,tensors,files)
            entries[name] = entry
        except (KeyError, ValueError, TypeError, OSError) as error:
            gaps.append({'api':name,'reason':str(error)})
    if not entries:
        raise ValueError('该模块没有可重放的原生 API：' + str(gaps))
    paths = {p for entry in entries.values() for p in filenames(entry)}
    path = destination / 'dump.json'
    write_json(path, {**original,'dump_data_dir':'dump_tensor_data','data':entries})
    return {'api_names':list(entries), 'dump_json':file_ref(path,destination),
            'native_dump':source, 'construct':hierarchy, 'dump_files':[files[p] for p in sorted(paths)]}, gaps
