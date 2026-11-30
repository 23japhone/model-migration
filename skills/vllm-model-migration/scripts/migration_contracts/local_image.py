"""固定本地镜像的实测路线；官方配套结论单独记录。"""
import re


def pinned(request):
    if not isinstance(request, dict):
        return None
    image = request.get('expected_image_id')
    if request.get('source') == 'reuse' and isinstance(image, str) and re.fullmatch('sha256:[a-f0-9]{64}', image):
        return image


def prepared(receipt):
    image = receipt.get('tasks', {}).get('image', {})
    request = image.get('request') or {}
    actual = (image.get('asset') or {}).get('image_id')
    return actual if actual and pinned(request) == actual and image.get('status') == 'completed' else None


def installed_sources(sources, image):
    if set(sources) != {'vllm', 'vllm_ascend'}:
        return False
    return all(row.get('kind') == 'installed_package' and row.get('image_id') == image
               and row.get('distribution', '').replace('-', '_').lower() == name
               for name, row in sources.items())


def deployed(request):
    service = request.get('service', {})
    return (service.get('docker') or service.get('identity') or {}).get('image_id')


def matches(precheck, verify):
    image = precheck.get('inputs', {}).get('local_trial_image_id')
    return bool(image and image == deployed(verify) and 'build' not in verify
                and installed_sources(precheck['inputs']['sources'], image))

def preparation_ready(receipt, verify):
    materials = receipt['conclusions'].get('version_materials')
    if materials == 'pass':
        return True
    image = prepared(receipt)
    return materials == 'not_evaluated' and image and image == deployed(verify) and 'build' not in verify


def missing_materials(request, records, image):
    return image and 'target' in request and all(record['conclusion'] == 'pass' for record in records)
