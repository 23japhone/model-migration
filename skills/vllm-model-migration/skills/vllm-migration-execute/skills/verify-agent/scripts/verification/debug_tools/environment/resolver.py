"""先解析依赖，再只安装已校验的新 wheel，避免 pip 替换服务环境。"""
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from . import artifacts


OFFLINE_PIP = """import runpy, sys
def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
        raise OSError('离线 wheelhouse 禁止网络访问')
sys.addaudithook(offline)
runpy.run_module('pip', run_name='__main__')
"""


def pip(arguments, *, offline):
    clean = {k: v for k, v in os.environ.items() if not k.startswith('PIP_')}
    clean['PIP_CONFIG_FILE'] = os.devnull
    entrypoint = ['-c', OFFLINE_PIP] if offline else ['-m', 'pip']
    command = [sys.executable, *entrypoint, '--isolated', '--disable-pip-version-check',
               '--no-input', '--no-cache-dir', *arguments]
    result = subprocess.run(command, env=clean, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        errors = [line for line in result.stdout.splitlines() if 'error' in line.lower()]
        detail = re.sub(r'https?://\S+', '[URL]', '\n'.join(errors[-3:]))
        raise ValueError('pip 失败：' + (detail or '退出码 ' + str(result.returncode)))


def new_wheel(item, folder, offline):
    name = item['metadata']['name']
    try:
        existing = metadata.version(name)
    except metadata.PackageNotFoundError:
        pass
    else:
        raise ValueError(f'安装需要替换已有依赖 {name}=={existing}')
    if name.lower().replace('_', '-') in ('torch', 'torch-npu', 'vllm', 'vllm-ascend'):
        raise ValueError('调试工具不能安装推理栈依赖 ' + name)
    info = item['download_info']
    url = urlsplit(info['url'])
    if not unquote(url.path).endswith('.whl'):
        raise ValueError('解析结果必须是 wheel：' + name)
    checksum = info['archive_info']['hashes']['sha256']
    if url.scheme == 'file':
        path = Path(unquote(url.path))
        if not path.resolve().is_relative_to(folder) or artifacts.digest(path) != checksum:
            raise ValueError('解析后的本地 wheel 路径或摘要发生变化')
        return path
    if offline or url.scheme != 'https':
        raise ValueError('解析结果指向离线目录外的制品')
    return artifacts.fetch(info['url'], folder, Path(unquote(url.path)).name, checksum)


def install(path, folder, offline):
    report = folder / 'resolve.json'
    source = ['--no-index', '--find-links', str(folder)] if offline else ['--index-url', 'https://pypi.org/simple']
    pip(['install', '--no-user', '--dry-run', '--report', str(report), '--only-binary=:all:', *source, str(path)],
        offline=offline)
    plan = json.loads(report.read_text())['install']
    wheels = [new_wheel(item, folder, offline) for item in plan]
    if not wheels or path not in wheels:
        raise ValueError('pip 解析结果缺少选定的调试 wheel')
    pip(['install', '--no-user', '--no-index', '--no-deps', *map(str, wheels)], offline=True)
    return [{'wheel': item.name, 'sha256': artifacts.digest(item)} for item in wheels]
