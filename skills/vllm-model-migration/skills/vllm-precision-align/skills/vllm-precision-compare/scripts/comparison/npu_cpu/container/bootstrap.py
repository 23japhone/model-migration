"""由已绑定的服务 Python 启动独立进程，解包本次比较器，回传 CPU 数值结果。"""
import base64
from contextlib import redirect_stdout
from decimal import Decimal
from importlib.metadata import version
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def compare(payload, thresholds, torch):
    if 'w8a8_row' in payload:
        if payload.get('size',1) > 1:
            from comparison.npu_cpu.w8a8.parallel import observed_apis
            return {'apis':observed_apis(payload['w8a8_row'], payload['size'], thresholds, torch)}
        from comparison.npu_cpu.w8a8.replay import observed_apis
        return {'apis':observed_apis(payload['w8a8_row'], thresholds, torch)}
    from comparison.npu_cpu.l0 import numeric_report
    return numeric_report(payload['capture'], payload['size'], thresholds, torch)


def main():
    payload = json.load(sys.stdin, parse_float=Decimal)
    python = Path(sys.executable)
    executable = str(python.resolve(strict=True))
    if str(python) != payload['python'] or executable != payload['executable_realpath']:
        raise ValueError('容器 Python 与 NPU 采集解释器不一致')
    with TemporaryDirectory(prefix='vllm-l0-cpu-') as directory:
        with ZipFile(io.BytesIO(base64.b64decode(payload.pop('archive')))) as archive:
            archive.extractall(directory)
        sys.path.insert(0, str(Path(directory) / 'scripts'))
        with redirect_stdout(sys.stderr):
            import torch
            from comparison.tensor.contract import policy
            from comparison.evidence import json_text
            defaults, overrides = payload['thresholds']
            thresholds = {dtype: policy(p) for dtype, p in defaults.items()}, policy(overrides)
            with torch.device('cpu'):
                result = compare(payload, thresholds, torch)
        if str(python.resolve(strict=True)) != executable:
            raise ValueError('L0 复算期间解释器变化')
        result['worker'] = {'python': str(python), 'executable_realpath': executable,
                            'torch_version': version('torch'), 'device': 'cpu'}
        print('VLLM_L0_RESULT=' + json_text(result))


if __name__ == '__main__':
    main()
