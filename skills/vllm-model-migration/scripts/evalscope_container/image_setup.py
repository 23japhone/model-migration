"""Docker 构建内创建独立 CPU venv，调用原版安装器并保存其实际回执。"""
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import sys

HERE = Path(__file__).resolve().parent


def torch_wheel(pip, wheelhouse, download_dir):
    source = wheelhouse
    if not source.is_dir():
        source = download_dir
        subprocess.run([*pip, 'download', '--no-deps', '--only-binary=:all:', '--index-url',
                        'https://download.pytorch.org/whl/cpu', '--dest', str(source), 'torch'], check=True)
    wheels = list(source.glob('torch-*.whl'))
    if len(wheels) != 1:
        raise ValueError('CPU wheelhouse 必须包含唯一一个适配本镜像 Python 和架构的 torch wheel')
    return wheels[0]


def install_dependencies(python):
    pip = [python, '-I', '-m', 'pip', '--disable-pip-version-check']
    index = runpy.run_path(str(HERE / 'install_evalscope.py'))['PIP_INDEX_URL']
    install = [*pip, 'install', '--index-url', index]
    wheelhouse = Path('/opt/evalscope-wheels')
    if wheelhouse.is_dir():
        os.environ['PIP_FIND_LINKS'] = str(wheelhouse)
    with tempfile.TemporaryDirectory() as tmp:
        wheel = torch_wheel(pip, wheelhouse, Path(tmp))
        subprocess.run([*install, str(wheel)], check=True)
    version = subprocess.check_output(
        [python, '-I', '-c', 'from importlib.metadata import version; print(version("torch"))'], text=True).strip()
    constraint = HERE / 'cpu-torch-constraint.txt'
    constraint.write_text('torch===' + version + '\n')
    os.environ['PIP_CONSTRAINT'] = str(constraint)
    subprocess.run([*install, 'transformers', 'tokenizers', 'jinja2'], check=True)


def main():
    options = json.loads((HERE / 'options.json').read_text())
    venv = Path(options['venv'])
    python = str(venv / 'bin/python')
    if venv.exists() and any(venv.iterdir()):
        raise ValueError('评测 venv 目标在基础镜像中已经存在且非空')
    subprocess.run([options['python'], '-I', '-m', 'venv', str(venv)], check=True)
    install_dependencies(python)
    argv = [sys.executable, '-I', str(HERE / 'install_evalscope.py'),
            '--python', options['python'], '--venv', str(venv)]
    if 'version' in options:
        argv.extend(['--version', options['version']])
    if options.get('upgrade'):
        argv.append('--upgrade')
    # pip 输出进入 Docker 构建日志，完整末尾 JSON 保留给准备阶段。
    with (HERE / 'install.log').open('w') as log:
        with subprocess.Popen(argv, stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
        if proc.returncode:
            raise SystemExit(proc.returncode)
    subprocess.run([python, '-I', '-c',
                    'import torch, transformers, tokenizers, jinja2; '
                    'assert torch.version.cuda is None and torch.version.hip is None; '
                    'from importlib.util import find_spec; '
                    'assert find_spec("torch_npu") is None and find_spec("vllm") is None'], check=True)
    (HERE / 'image-path').write_text(os.environ['PATH'])


if __name__ == '__main__':
    main()
