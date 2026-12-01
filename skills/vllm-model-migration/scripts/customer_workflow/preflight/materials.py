"""准备阶段能从同一份观察中核实的资产和配方。"""
from pathlib import Path

from migration_contracts.local_image import pinned
from ..compile.generation import TEMPLATE_OPTIONS


def compare(report, field, expected, actual, basis):
    if actual != expected:
        report.issue(field, expected, actual, basis)


def inspect(task, observed, recipe, image, report):
    resolution = report.mapping(observed.get('model_resolution', {}), 'model_resolution')
    request = report.mapping(resolution.get('request', {}), 'model_resolution.request')
    path = task['model']['path']
    if isinstance(path, str) and isinstance(request.get('path'), str):
        compare(report, 'model_resolution.request.path', str(Path(path).resolve()), str(Path(request['path']).resolve()),
                '客户明确指定的模型目录')
    target = report.mapping(observed.get('target', {}), 'target')
    if 'recipe' in image:
        image_recipe(image, target, report)
    for name in ('max_num_seqs', 'model_max_context'):
        if name in recipe and (type(recipe[name]) is not int or recipe[name] <= 0):
            report.issue('deployment.' + name, '正整数', recipe[name], '容量规划契约')
    options = recipe.get('server_options')
    if isinstance(options, dict):
        for name in options:
            if name.replace('-', '_') in TEMPLATE_OPTIONS:
                report.issue('deployment.server_options.' + name, '使用已核验的模型原生模板', name, '功能输入与服务共用 tokenizer')
    resources = recipe.get('container_resources')
    if isinstance(resources, dict) and set(resources) != {'memory', 'shm_size', 'cpus'}:
        report.issue('deployment.container_resources', ['cpus', 'memory', 'shm_size'], sorted(resources), '容器资源契约')


def image_recipe(image, target, report):
    recipe = report.mapping(image['recipe'], 'image_request.recipe')
    source = recipe.get('source_ref')
    if isinstance(source, str):
        repo = source.partition('@')[0].split('/')[-1].partition(':')[0]
        if repo != 'vllm-ascend' and not (pinned(image) and source in (image.get('reference'), pinned(image))):
            report.issue('image_request.recipe.source_ref', 'vLLM-Ascend 上游镜像或已固定 ID 的本地镜像', source, '镜像配方来源')
    for name in ('vllm', 'vllm_ascend'):
        if name in recipe and name in target:
            compare(report, 'image_request.recipe.' + name, target[name], recipe[name], '准备目标与配方版本')


def installed_versions(recipe, image, report):
    runtime = recipe.get('runtime')
    if not isinstance(runtime, dict) or not isinstance(runtime.get('versions'), dict):
        return
    observed = recipe.get('sources')
    if not isinstance(observed, dict):
        return
    target = recipe.get('derived_image_id') or image.get('expected_image_id')
    for name, row in observed.items():
        if not isinstance(row, dict) or row.get('kind') != 'installed_package':
            continue
        field = 'deployment.sources.' + name
        package = name.replace('_', '-')
        if isinstance(row.get('distribution'), str):
            compare(report, field + '.distribution', package, row['distribution'].lower().replace('_', '-'), '安装包来源')
        actual = runtime['versions'].get(package, runtime['versions'].get(name))
        if actual is not None and 'version' in row:
            compare(report, field + '.version', actual, row['version'], '同一镜像的完整安装版本')
        if target and 'image_id' in row:
            compare(report, field + '.image_id', target, row['image_id'], '源码须来自部署所用镜像')
