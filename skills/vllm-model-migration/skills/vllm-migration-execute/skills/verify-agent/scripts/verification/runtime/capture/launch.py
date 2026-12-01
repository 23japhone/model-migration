"""为本次服务复制并封存适配器，在受支持的 Python/vLLM 入口加载它。"""
from pathlib import Path
import shutil

from ...evidence import sha256
from migration_contracts.capture_argv import prepared_command


def stage(receipt):
    config = receipt['config']
    folder = Path(config['path']).parent / 'adapters'
    source = Path(__file__).with_name('adapters')
    folder.mkdir()
    files = {}
    for path in sorted(source.rglob('*.py')):
        name = path.relative_to(source).as_posix()
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        files[name] = sha256(dest)
    receipt['adapter_files'] = files


def command(request):
    receipt = request.get('_capture_preparation', {})
    if receipt.get('status') != 'prepared':
        return request['service']['command']
    return prepared_command(request, receipt)
