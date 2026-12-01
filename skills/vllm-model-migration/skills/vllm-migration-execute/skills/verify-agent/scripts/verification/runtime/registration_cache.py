"""只在新建载体的导入环境可归因到固定准备镜像时复用已通过的注册检查。"""
from pathlib import Path

from task_assets.store import directory, location
from ..evidence import read_bound
from . import docker
from .command import run


def cache_entry(request, resource, checked, bundle, attempt):
    if directory() is None or resource.get('ownership') != 'owned' or resource['kind'] != 'docker':
        return None
    if 'build' in request or checked.get('mode') != 'source' or checked['runtime'].get('plugins'):
        return None
    handoff = request.get('handoffs', {}).get('prepare')
    image = resource['identity']['image_id']
    if not handoff or (read_bound(handoff)['tasks']['image'].get('asset') or {}).get('image_id') != image:
        return None
    runtime = request['runtime']
    if {'PYTHONPATH', 'PYTHONHOME', 'VLLM_PLUGINS', 'LD_PRELOAD'}.intersection(runtime['env']):
        return None
    current = docker.inspect(resource['identity']['container_id'], attempt, 'registration-container')
    docker.assert_identity(resource['identity'], current)
    mounts = current['raw'].get('Mounts')
    if not model_mount_only(mounts, request['model']) or custom_roots(checked, mounts):
        return None
    if not clean_filesystem(current, attempt):
        return None
    return location('registration-v1', [image, current['raw']['Config'].get('Env'), mounts, checked, bundle,
                    runtime, request['model'], request['_architectures'], request['npu']['devices']])


def clean_filesystem(current, attempt):
    try:
        changes = run(['docker', 'diff', current['container_id']], attempt / 'registration-filesystem')
    except (OSError, RuntimeError, ValueError):
        return False
    if any(line[2:] != '/tmp' and not line[2:].startswith('/tmp/vllm-verify-') for line in changes.splitlines()):
        return False
    return True


def model_mount_only(mounts, model):
    if not isinstance(mounts, list) or len(mounts) != 1:
        return False
    row = mounts[0]
    if row.get('Type') != 'bind' or row.get('RW') is not False:
        return False
    destination = Path(row['Destination'])
    root = Path(model['runtime_root'])
    return root.is_relative_to(destination) and Path(row['Source']) / root.relative_to(destination) == Path(model['root'])


def custom_roots(checked, mounts):
    roots = checked['runtime'].get('import_roots', [])
    blocked = [Path('/tmp'), *(Path(row['Destination']) for row in mounts)]
    if not roots:
        return True
    return any(Path(root).is_relative_to(path) or path.is_relative_to(root) for root in roots for path in blocked)
