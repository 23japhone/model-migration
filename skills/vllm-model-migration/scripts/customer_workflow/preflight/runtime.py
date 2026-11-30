"""镜像和配方有依据时，提前识别当前版本不支持的启动参数及通信设置。"""
from coordination.runtime import sources


def image_cli(recipe, image, report):
    reference = recipe.get('image_observation')
    if reference is None:
        if recipe.get('server_options'):
            report.pending.append('deployment.image_observation.server_options')
        return
    field = 'deployment.image_observation'
    try:
        observed = sources.bound(reference)
    except (OSError, KeyError, ValueError, TypeError) as error:
        report.issue(field, '实际镜像观察回执', '引用不可读或已变化', str(error))
        return
    if not isinstance(observed, dict):
        report.issue(field, '镜像观察对象', type(observed).__name__, '镜像观察回执格式')
        return
    target = recipe.get('derived_image_id') or image.get('expected_image_id')
    if not target:
        report.pending.append(field + '.image_id')
        return
    if observed.get('image_id') != target:
        report.issue(field + '.image_id', target, observed.get('image_id'), '最终部署镜像')
        return
    supported = observed.get('server_options')
    if not isinstance(supported, list) or not all(isinstance(flag, str) for flag in supported):
        report.pending.append(field + '.server_options')
        return
    for name in recipe.get('server_options', {}):
        flag = '--' + name.replace('_', '-').partition('.')[0]
        if flag not in supported:
            report.issue('deployment.server_options.' + name, '目标原生解析器列出的选项', flag,
                         '固定镜像中 api_server --help 的实际解析器')


def requirement(recipe):
    value = sources.bound(recipe['communication_requirements'])
    if not isinstance(value, dict) or type(value.get('tensor_parallel_size')) is not int or value['tensor_parallel_size'] < 1:
        raise ValueError('通信资料须声明正整数 tensor_parallel_size')
    env = value.get('required_env')
    if not isinstance(env, dict) or not all(name and isinstance(v, str) for name, v in env.items()):
        raise ValueError('通信资料 required_env 须为变量名到字符串值的映射')
    return value


def communication(recipe, count):
    value = requirement(recipe)
    if value['tensor_parallel_size'] != count:
        return []
    environment = recipe['runtime']['env']
    return [(name, expected, environment.get(name)) for name, expected in value['required_env'].items()
            if environment.get(name) != expected]


def inspect_communication(recipe, task, report):
    if 'communication_requirements' not in recipe:
        return
    try:
        value = requirement(recipe)
    except (ValueError, KeyError, OSError, TypeError) as error:
        report.issue('deployment.communication_requirements', '绑定实际 TP 的通信要求', '资料无效', str(error))
        return
    counts = possible_counts(recipe, task)
    if counts is not None and value['tensor_parallel_size'] not in counts:
        return
    if counts != {value['tensor_parallel_size']}:
        report.pending.append('deployment.communication_requirements.actual_tp')
        return
    runtime = report.mapping(recipe.get('runtime', {}), 'deployment.runtime')
    env = report.mapping(runtime.get('env', {}), 'deployment.runtime.env')
    for name, expected in value['required_env'].items():
        if env.get(name) != expected:
            report.issue('deployment.runtime.env.' + name, expected, env.get(name), '唯一可选 TP 的通信配方要求')


def possible_counts(recipe, task):
    pool = task['environment']['available_npu_devices']
    capacity = recipe.get('capacity_spec')
    allowed = capacity.get('allowed_tp') if isinstance(capacity, dict) else None
    if isinstance(allowed, list) and all(type(count) is int for count in allowed):
        return {count for count in allowed if not isinstance(pool, list) or count <= len(pool)}
    return {1} if isinstance(pool, list) and len(pool) == 1 else None


def verify_communication(recipe, allocation):
    if 'communication_requirements' in recipe:
        conflicts = communication(recipe, allocation['tensor_parallel_size'])
        if conflicts:
            raise ValueError('实际 TP 的通信环境与资料不符：' + ', '.join(row[0] for row in conflicts))
