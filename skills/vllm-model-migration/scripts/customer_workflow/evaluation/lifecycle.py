"""正式环境准备与预览分离；安装前后保护实际绑定。"""
from evalscope_container import validate as validate_runtime
from evalscope_installation import STRINGS
from coordination.runtime.evidence import EvidenceError
from coordination.runtime import sources
from . import history, probe


class UpgradeRequiresNewRun(ValueError):
    """已验证的升级候选镜像需要独立运行，原环境继续可用。"""


def invalidate(session, reason):
    session.value['evalscope_environment'] = {**session.value['evalscope_environment'], 'invalidated': True}
    session.save()
    raise ValueError(reason + '，必须使用新 run-id；旧精度结果不可复用')


def bind_environment(session, result):
    binding = {'python': result['python'], 'version': result['versions']['evalscope']}
    if 'runtime' in result:
        binding['runtime'] = validate_runtime(result['runtime'])
    old = session.value.get('evalscope_environment')
    if old is not None and old != binding:
        invalidate(session, '实际镜像、Python 或 EvalScope 版本变化')
    session.value['evalscope_environment'] = binding
    session.save()


def remember(session, plan, request):
    try:
        selected = plan.selection or {
            'options': {name: plan.options[name] for name in STRINGS if name in plan.options},
            'source': session.artifact('evalscope-install-selection', request),
            **({'container': plan.container} if plan.container is not None else {})}
    except (OSError, ValueError) as error:
        raise EvidenceError('安装选择证据不可写或已损坏') from error
    session.value['evalscope_install_selection'] = selected
    session.save()


def failed_installation(session, options, binding, original):
    try:
        probe.check(session, options, binding)
    except EvidenceError:
        raise
    except probe.Changed as error:
        invalidate(session, '安装失败后确认环境变化：' + str(error) + '；原失败：' + str(original))
    except (OSError, ValueError, RuntimeError) as error:
        session.step('environment_post_failure_check', 'blocked',
                     diagnostic={'message': str(error), 'installation_error': str(original)})
    else:
        session.step('environment_post_failure_check', 'completed', value={'binding_unchanged': True})


def attempt(session, work_root, request, operation, step):
    try:
        return operation(session, step, 'vllm-migration-prepare', request, work_root)
    except EvidenceError:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        binding = session.value.get('evalscope_environment')
        if binding:
            failed_installation(session, request['install'], binding, error)
        raise


def previous_success(session, plan, binding):
    previous = session.ready('environment')
    if plan.container is not None:
        row = session.value['steps'].get('environment', {})
        if previous is None and row.get('receipt'):
            # 临时探测失败只更新步骤状态，原成功回执仍可验证并恢复。
            previous = sources.bound(row['receipt'])
        if previous is None or previous.get('status') != 'completed':
            raise ValueError('已绑定镜像缺少可复核的成功准备回执，要求新 run-id')
        proven = history.recovered(session.value, row)
        if proven.get('container') != plan.container or any(
                proven['options'][key] != plan.options[key] for key in ('python', 'venv')):
            raise ValueError('成功准备回执与已绑定镜像安装选择不同，要求新 run-id')
    if previous and previous.get('operation') == 'evalscope_environment':
        result = previous['result']
        probe.cli(result, plan.options, binding)
        return result
    return None


def run(session, work_root, plan, operation):
    request = {'operation': 'evalscope_environment', 'install': plan.options}
    if plan.container is not None:
        request['container'] = plan.container
    if plan.is_preview:
        if not plan.options:
            raise ValueError(plan.problem)
        result = operation(session, 'environment_preview', 'vllm-migration-prepare', request, work_root)
        if result.get('status') != 'not_run':
            raise ValueError('安装帮助或预览不得产生就绪结论')
        return {**result, **({'notice': plan.problem} if plan.problem else {})}
    if plan.problem:
        raise ValueError(plan.problem)
    binding = session.value.get('evalscope_environment')
    if binding:
        try:
            probe.check(session, plan.options, binding)
        except probe.Changed as error:
            invalidate(session, str(error))
        if not plan.options.get('upgrade'):
            result = previous_success(session, plan, binding)
            if result is not None:
                remember(session, plan, request)
                session.step('environment', 'completed')
                return result
    remember(session, plan, request)
    return install(session, work_root, request, operation, binding)


def install(session, work_root, request, operation, binding):
    step = 'environment_upgrade' if binding and 'container' in request else 'environment'
    if step == 'environment_upgrade':
        session.step(step, 'running', candidate_runtime=None, diagnostic=None, request=None, receipt=None)
    result = attempt(session, work_root, request, operation, step)
    if ('container' in request) != ('runtime' in result):
        raise ValueError('安装回执与所选 EvalScope 执行环境类型不一致')
    if step == 'environment_upgrade':
        candidate = validate_runtime(result['runtime'])
        if candidate != binding['runtime']:
            reason = '升级成功生成新镜像，使用候选镜像须新 run-id'
            session.step(step, 'blocked', candidate_runtime=candidate, diagnostic={'message': reason})
            raise UpgradeRequiresNewRun(reason)
    bind_environment(session, result)
    if step == 'environment_upgrade':
        upgraded = session.value['steps'][step]
        session.step('environment', 'completed', request=upgraded['request'], receipt=upgraded['receipt'])
    return result
