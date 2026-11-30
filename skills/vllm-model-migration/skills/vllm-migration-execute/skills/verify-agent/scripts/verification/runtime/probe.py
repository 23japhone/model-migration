"""在目标解释器中只读采集版本、文件和原生NPU；通过stdin接收JSON。"""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys


def state(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def inspect_files(files, model_states=None):
    result = {}
    for name, expected in files.items():
        path = Path(name)
        before = state(path)
        if before == (model_states or {}).get(name):
            result[name] = {'sha256': expected, 'match': True, 'source': 'verified_host_bind'}
            continue
        digest = hashlib.sha256()
        if path.is_symlink() and name not in (model_states or {}):raise ValueError('载体文件为符号链接')
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):digest.update(block)
        if state(path) != before:
            raise ValueError('载体文件在读取期间发生变化')
        result[name] = {'sha256': digest.hexdigest(), 'match': digest.hexdigest() == expected}
    return result


def parse_server_options(argv):
    if argv is None:
        return {'status': 'not_requested'}
    from importlib import import_module
    module = import_module('vllm.entrypoints.openai.api_server')
    factory = getattr(module, 'make_arg_parser', None)
    parser_type = getattr(module, 'FlexibleArgumentParser', None)
    if factory is None or parser_type is None:
        return {'status': 'not_evaluated', 'reason': '此版本未公开 API server 参数解析工厂'}
    try:
        parser = factory(parser_type())
    except (AttributeError, TypeError):
        return {'status': 'not_evaluated', 'reason': '当前解析器构造接口与探针不兼容'}
    try:
        parser.parse_args(argv)
    except SystemExit as error:
        return {'status': 'invalid_input', 'exit_code': error.code}
    return {'status': 'pass'}


def main():
    request = json.load(sys.stdin)
    import torch
    import torch_npu
    result = {'server_arguments': parse_server_options(request.get('server_args')),
              'executable': sys.executable, 'executable_realpath': str(Path(sys.executable).resolve()),
              'versions': {name: metadata.version(name) for name in request['versions']},
              'files': inspect_files(request['files'], request.get('model_states')), 'npu_count': torch.npu.device_count(),
              'device_names': [torch.npu.get_device_name(i) for i in range(torch.npu.device_count())]}
    print('VLLM_VERIFY_JSON=' + json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':main()
