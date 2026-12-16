"""把启动、源码和注册请求中已可判定的冲突定位到观察字段。"""
from pathlib import Path

from coordination.cli import read_request
from tuning_handoff.deployment import encoded
from .runtime import image_cli, inspect_communication
from . import materials
from ..compile.deployment import RESERVED_OPTIONS, runtime_source_path


def options(value, report):
    for key, item in report.mapping(value, 'deployment.server_options').items():
        field = 'deployment.server_options.' + key
        if key.replace('-', '_') in RESERVED_OPTIONS:
            report.issue(field, '由部署编译器生成', key, '同一启动选项不能重复指定')
            continue
        try:
            encoded(item)
        except ValueError as error:
            report.issue(field, '可编码的启动参数', type(item).__name__, str(error))


def sources(value, report):
    from task_assets.source_tree import snapshot
    for name, item in report.mapping(value, 'deployment.sources').items():
        field = 'deployment.sources.' + name
        source = report.mapping(item, field)
        if 'runtime_path' in source:
            try:
                runtime_source_path(source, field)
            except ValueError as error:
                report.issue(field + '.runtime_path', '容器内安装包绝对路径', source['runtime_path'], str(error))
        path = source.get('path')
        if name == 'vllm' and isinstance(path, str) and Path(path).is_absolute():
            registry = Path(path) / 'vllm/model_executor/models/registry.py'
            if not registry.is_file():
                report.issue(field + '.path', '根目录下含 vllm/model_executor/models/registry.py', path, '静态预检读取路径')
        if isinstance(path, str) and Path(path).is_absolute() and 'expected_identity' in source:
            try:
                _, actual = snapshot(path)
            except (OSError, ValueError) as error:
                report.issue(field + '.path', '有效的预检源码目录', path, str(error))
            else:
                if actual != source['expected_identity']:
                    report.issue(field + '.expected_identity', actual, source['expected_identity'], '实际 Python 源码清单')


def registration(recipe, report):
    spec = report.mapping(recipe['registration_check'], 'deployment.registration_check')
    if 'request' not in spec:
        report.pending.append('deployment.registration_check.request')
        return
    path = spec['request']
    field = 'deployment.registration_check.request'
    try:
        value = read_request(Path(path))
    except (TypeError, ValueError, OSError):
        report.issue(field, '可读取的注册请求 JSON', path, '容器注册检查使用此宿主文件')
        return
    request = report.mapping(value, field)
    target = report.mapping(request.get('target'), field + '.target')
    runtime = report.mapping(recipe.get('runtime', {}), 'deployment.runtime')
    versions = report.mapping(runtime.get('versions', {}), 'deployment.runtime.versions')
    installed = versions.get('vllm-ascend', versions.get('vllm_ascend'))
    if isinstance(installed, str) and 'vllm_ascend' in target:
        expected = installed.split('+', 1)[0]
        if expected != target['vllm_ascend']:
            report.issue(field + '.target.vllm_ascend', expected, target['vllm_ascend'],
                         '注册探针比较 vllm-ascend 发行版本时移除本地版本后缀')
    files = report.mapping(runtime.get('files', {}), 'deployment.runtime.files')
    for section, name, digest in [('target', 'registry_path', 'registry_sha256'),
                                  ('implementation', 'path', 'sha256')]:
        row = report.mapping(request.get(section, {}), field + '.' + section)
        if files and isinstance(row.get(name), str) and files.get(row[name]) != row.get(digest):
            report.issue(field + '.' + section + '.' + digest, files.get(row[name]), row.get(digest),
                         '实际运行文件清单与注册请求须固定同一文件')


def inspect(task, observed, report):
    image = report.mapping(observed.get('image_request', {}), 'image_request')
    explicit = task['environment']['image_name']
    if isinstance(explicit, str) and 'reference' in image and image['reference'] != explicit:
        report.issue('image_request.reference', explicit, image['reference'], '客户显式镜像')
    recipe = report.mapping(observed.get('deployment', {}), 'deployment')
    from migration_contracts import graph_mode
    mode = graph_mode.requested(task)
    if mode in graph_mode.MODES:
        try:
            graph_mode.for_task(task, recipe, dict(recipe.get('server_options', {})), 1, quantized=True)  # 资产绑定后复核 dtype
        except (TypeError, ValueError, KeyError) as error:
            report.issue('deployment.server_options', mode, recipe.get('server_options'), str(error))
    inspect_communication(recipe, task, report)
    materials.inspect(task, observed, recipe, image, report)
    materials.installed_versions(recipe, image, report)
    options(recipe.get('server_options', {}), report)
    if isinstance(recipe.get('server_options', {}), dict):
        image_cli(recipe, image, report)
    sources(recipe.get('sources', {}), report)
    if 'registration_check' in recipe:
        registration(recipe, report)
