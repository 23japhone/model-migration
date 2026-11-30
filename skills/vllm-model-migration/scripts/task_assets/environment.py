"""原生 adapter 与 tokenizer 结果绑定到实际解释器及包安装身份。"""
from importlib import metadata
import json
from pathlib import Path
import sys

from . import identity
from .store import directory, location, key


def environment_key():
    environment = []
    for name in ('evalscope', 'datasets', 'transformers', 'tokenizers', 'jinja2', 'torch', 'sentencepiece'):
        try:
            package = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            environment.append([name, None])
            continue
        installed = package_state(package)
        if installed is None:
            return None
        environment.append([name, package.version, installed])
    return [sys.version, sys.prefix, identity(Path(sys.executable)), environment]


def package_state(package):
    files = package.files
    direct = json.loads(package.read_text('direct_url.json') or '{}')
    if not files or direct.get('dir_info', {}).get('editable'):
        return None
    states = []
    for file in files:
        if file.suffix not in ('.py', '.so', '.pyd', '.json', '.jinja') and file.name != 'RECORD':
            continue
        path = Path(package.locate_file(file))
        info = path.stat()
        states.append([str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns])
    return key(sorted(states)) if states else None


def native(category, inputs):
    if directory() is None:
        return None
    try:
        environment = environment_key()
    except (OSError, ValueError, TypeError):
        return None
    if environment:
        return location(category, [environment, inputs])


def tokenizer_files(root):
    root = Path(root)
    return {str(path.relative_to(root)): identity(path) for path in root.rglob('*') if path.is_file()}
