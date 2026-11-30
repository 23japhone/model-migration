"""在包文件所在的目录解析 GPU 交付引用，保留旧版绝对引用身份。"""
from pathlib import Path

from alignment.evidence import bound
from alignment.request import fields, reference


def local_ref(item, root, portable=False):
    fields(item, ('path', 'sha256'))
    path = Path(item['path'])
    if path.is_absolute():
        if portable:
            raise ValueError('跨机 GPU 包引用须在包目录内使用相对路径')
    else:
        if not path.parts or '..' in path.parts or str(path) != item['path']:
            raise ValueError('GPU 包相对路径越界或不规范')
        path = root / path
    result = {**item, 'path': str(path)}
    reference(result)
    if path.resolve() != path:
        raise ValueError('GPU 证据路径经过符号链接')
    return result


def transfer_request(bundle, source, issued):
    if 'source' not in bundle:
        return None
    local = local_ref(bundle['source'], Path(source['path']).parent, portable=True)
    if not issued or local['sha256'] != issued.get('sha256'):
        raise ValueError('GPU 包的冻结请求与本次质量阶段实际签发的请求摘要不符')
    request = bound(local)
    if (request.get('format'), request.get('quality_report_sha256')) != (
            'gpu-token-collection-request-v1', bundle['quality_report_sha256']):
        raise ValueError('GPU 导出包与冻结请求的首轮质量报告不符')
    cases = {(row['subset'], row['sample_id']): row for row in request['cases']}
    if len(cases) != len(request['cases']):
        raise ValueError('GPU 冻结请求题号重复')
    return cases


def case_refs(row, source, portable):
    root = Path(source['path']).parent
    return {**row, **{key: local_ref(row[key], root, portable) for key in ('record','review') if key in row}}


def inventories(indexed, model):
    found, errors = [], []
    groups = {}
    for (side, _), row in indexed.items():
        if row:
            source = row['bundle']
            groups.setdefault((side, source['path'], source['sha256']), []).append(row['record'])
    for (side, path, digest), records in groups.items():
        source = {'path':path, 'sha256':digest}
        try:
            bundle = bound(source)
            if 'inventory' not in bundle:
                continue
            item = local_ref(bundle['inventory'], Path(path).parent, 'source' in bundle)
            inventory = bound(item)
            if (inventory.get('format'), inventory.get('hardware'), inventory.get('model_identity')) != (
                    'tensor-inventory-v1', side, model):
                raise ValueError('调用清单使用了其他设备或模型身份')
            if any(bound(record).get('topology') != inventory.get('topology') for record in records):
                raise ValueError('调用清单与预测记录的物理设备或 rank 顺序不同')
            if item not in found:
                found.append(item)
        except (KeyError, OSError, TypeError, ValueError) as error:
            errors.append({'source': source, 'reason': str(error)})
    return found, errors
