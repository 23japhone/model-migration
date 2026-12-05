"""在已复核的 NPU 解释器执行。私有临时目录仅保存本轮真实输入和原生 CSV。"""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def source(ref):
    path = Path(ref['path'])
    if not path.is_absolute() or path.resolve() != path or not path.is_file():
        raise ValueError('载体内原生 dump 或张量路径无效')
    return path


def stage(payload, folder):
    raw = source(payload['dump']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != payload['dump']['sha256']:
        raise ValueError('载体内的 dump 与宿主封存内容不符')
    dump = json.loads(raw)
    dump['data'] = {name: dump['data'][name] for name in payload['apis']}
    tensors = folder / 'dump_tensor_data'
    tensors.mkdir(mode=0o700)
    dump['dump_data_dir'] = str(tensors)
    for ref in payload['files']:
        path = source(ref)
        if path.parent != Path(payload['dump']['path']).parent / 'dump_tensor_data':
            raise ValueError('载体内张量不在该 dump 的真实数据目录')
        digest = hashlib.sha256()
        with path.open('rb') as stream, (tensors / path.name).open('xb') as target:
            for data in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(data)
                target.write(data)
        if digest.hexdigest() != ref['sha256']:
            raise ValueError('载体内真实输入发生变化：' + path.name)
    projected = folder / 'dump.json'
    projected.write_text(json.dumps(dump, allow_nan=False), encoding='utf-8')
    return projected


def csv_pair(out):
    summaries = list(out.glob('accuracy_checking_result_*.csv'))
    if len(summaries) != 1:
        raise ValueError('本轮 acc_check 缺少唯一原生汇总')
    summary = summaries[0]
    detail = out / summary.name.replace('_result_', '_details_', 1)
    if list(out.glob('accuracy_checking_details_*.csv')) != [detail]:
        raise ValueError('本轮 acc_check 汇总与明细时间戳不匹配')
    return {key: {'name': path.name, 'bytes': base64.b64encode(path.read_bytes()).decode('ascii')}
            for key, path in [('summary', summary), ('details', detail)]}


def bind_dispatchers(bindings):
    if not bindings:
        return ''
    return ('from msprobe.pytorch.dump.api_dump.api_register import get_api_register\n'
            'registrar=get_api_register()\n'
            'registrar.initialize_hook(None)\n'
            'table=registrar.ori_api_attr.setdefault("pytorch.aten",{})\n'
            'for name,dispatcher in ' + repr(sorted(bindings.items())) + ':\n'
            '    op,overload=dispatcher.split(".")\n'
            '    packet=getattr(torch.ops.aten,op)\n'
            '    table[name]=[(packet,getattr(packet,overload))]\n')


def execute(payload, folder):
    executable = Path(payload['executable_realpath'])
    if Path(sys.executable).resolve() != executable or Path(payload['python']).resolve(strict=True) != executable:
        raise ValueError('载体的 Python 与部署实测解释器不符')
    dump = stage(payload, folder)
    out = folder / 'native'
    out.mkdir()
    # 同一个进程先核验 torch_npu，再调用官方 CLI，防止 msProbe 自动选择 CUDA。
    launch = ('import sys,torch,torch_npu\n'
              'from importlib.metadata import version\n'
              'if version("mindstudio-probe") != sys.argv.pop(1): raise RuntimeError("msProbe version changed")\n'
              'if not torch.npu.is_available() or int(sys.argv[-1]) >= torch.npu.device_count():\n'
              '    raise RuntimeError("selected NPU unavailable")\n'
              'from msprobe.msprobe import main\n' + bind_dispatchers(payload.get('aten_bindings')) +
              'sys.exit(main())')
    command = [payload['python'], '-B', '-c', launch, payload['msprobe_version'], 'acc_check', '-api_info', str(dump),
               '-o', str(out), '-d', str(payload['visible_index'])]
    with tempfile.TemporaryFile() as log:
        result = subprocess.run(command, executable=str(executable), cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        if result.returncode:
            log.seek(max(log.tell() - 1800, 0))
            return {'status': 'runtime_error', 'returncode': result.returncode,
                    'reason': log.read().decode('utf-8', errors='replace')}
    return {'status': 'completed', 'csv': csv_pair(out), 'returncode': result.returncode}


def main():
    payload = json.load(sys.stdin)
    try:
        with tempfile.TemporaryDirectory(prefix='msprobe-acc-check-') as directory:
            outcome = execute(payload, Path(directory))
    except (ValueError, KeyError, FileNotFoundError) as error:
        outcome = {'status': 'missing_evidence', 'reason': str(error)}
    except (OSError, subprocess.TimeoutExpired) as error:
        outcome = {'status': 'runtime_error', 'reason': str(error)}
    print(json.dumps(outcome, ensure_ascii=True))


if __name__ == '__main__':
    main()
