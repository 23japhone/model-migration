"""在路径解析与规范输入一致时复用公开 precheck 计划。"""
from pathlib import Path

from .store import directory, location, load, save


def canonical_paths(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('path', 'evidence_file', 'prepare_handoff') and (not isinstance(item, str) or Path(item) != Path(item).resolve()):
                return False
            if not canonical_paths(item):
                return False
    if isinstance(value, list):
        return all(canonical_paths(item) for item in value)
    return True


def entry(request):
    if directory() is not None and canonical_paths(request):
        return location('precheck-plan-v1', request)


def remember(request, normalized):
    save(entry(request), normalized)
    save(entry(normalized), normalized)


def previous(request):
    return load(entry(request))
