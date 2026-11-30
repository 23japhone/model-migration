"""预检源码目录的规范文件集合与内容摘要。"""
import hashlib
import json
from pathlib import Path

from . import record


def snapshot(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError('源码目录不存在')
    files = []
    for path in sorted(root.rglob('*.py')):
        name = path.relative_to(root)
        if {'.git', '__pycache__', '.venv'}.intersection(name.parts):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('源码包含越界符号链接')
        if len(files) >= 10000 or path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('源码文件数量或单文件大小超过预检上限')
        item = record(path)
        files.append({'path': name.as_posix(), 'size': item['size'], 'sha256': item['sha256']})
    if not files:
        raise ValueError('源码目录没有可核对的 Python 文件')
    raw = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return files, hashlib.sha256(raw).hexdigest()
