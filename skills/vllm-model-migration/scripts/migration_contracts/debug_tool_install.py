"""客户编排和 verify 共用的调试依赖离线来源契约。"""
from pathlib import Path


def validate(options):
    if not isinstance(options, dict) or set(options) != {'wheelhouse'}:
        raise ValueError('debug_tool_install 须提供 wheelhouse')
    path = options['wheelhouse']
    if not isinstance(path, str) or not Path(path).is_absolute() or Path(path) == Path('/'):
        raise ValueError('wheelhouse 须为专用目录的绝对路径')
    if '..' in Path(path).parts or any(c in path for c in ('\0', ',', '\n')):
        raise ValueError('wheelhouse 路径含不支持的字符或上级目录')
