"""仅凭真实只读 bind 和同一文件状态沿用宿主模型摘要。"""
from pathlib import Path

from model_cache import checked
from task_assets import identity
from task_assets.store import directory, load, location
from . import docker


def mounted_source(path, mounts):
    candidates = [row for row in mounts if path.is_relative_to(row['Destination'])]
    if not candidates:
        return None
    row = max(candidates, key=lambda item: len(Path(item['Destination']).parts))
    if row.get('Type') == 'bind' and row.get('RW') is False:
        return Path(row['Source']) / path.relative_to(row['Destination'])
    return None


def tickets(model, resource, attempt):
    if directory() is None or resource['kind'] != 'docker':
        return {}
    try:
        current = docker.inspect(resource['identity']['container_id'], attempt, 'model-bind')
    except (OSError, ValueError, RuntimeError):
        return {}
    docker.assert_identity(resource['identity'], current)
    mounts = current['raw'].get('Mounts', [])
    host = Path(model['root'])
    result = {}
    for name, digest in model['files'].items():
        path = host / name
        target = Path(model['runtime_root']) / name
        if mounted_source(target, mounts) != path:
            continue
        checked(host, name)
        cached = load(location('file', str(path)))
        if cached and cached['record']['sha256'] == digest and cached['state'] == identity(path):
            result[str(target)] = cached['state'][-1]
    return result
