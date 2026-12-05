"""运行时挂点的事件契约。实际文件摘要仅用于绑定同一次部署。"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import sys

INPUT = 'vllm.v1.engine.input_processor'
SCHEDULER = 'vllm.v1.core.sched.scheduler'
RUNNER = 'vllm_ascend.worker.model_runner_v1'
CHAT = 'vllm.entrypoints.openai.chat_completion.serving'
TEXT = 'vllm.entrypoints.openai.completion.serving'
EXECUTOR = 'vllm.v1.executor.multiproc_executor'
CORE = 'vllm.v1.engine.core'
GRAPH = 'vllm_ascend.compilation.acl_graph'

EVENTS = {
    INPUT: ('InputProcessor', ('assign_request_id',)),
    SCHEDULER: ('Scheduler', ('schedule', 'update_from_output', '_update_request_with_output')),
    RUNNER: ('NPUModelRunner', ('load_model', 'execute_model', '_model_forward', 'sample_tokens')),
    CHAT: ('OpenAIServingChat', ('create_chat_completion',)),
    TEXT: ('OpenAIServingCompletion', ('create_completion',)),
    EXECUTOR: ('MultiprocExecutor', ('_get_output_rank',)),
    CORE: ('EngineCore', ('__init__',)),
    GRAPH: ('ACLGraphWrapper', ('__call__',)),
}


def enabled(root):
    roles = {INPUT, SCHEDULER, RUNNER, CHAT, TEXT}
    roles.add(CORE)
    for marker, role in [('parallel.json', EXECUTOR), ('async-batch.json', CORE), ('graph.json', GRAPH)]:
        if (root / marker).is_file():
            roles.add(role)
    return roles


# These are framework roles and method contracts, not release numbers. Prefer the
# declared export, then a unique local implementation at the corresponding boundary.
BOUNDARIES = {
    INPUT: ('vllm.', r'input_processor'),
    SCHEDULER: ('vllm.', r'scheduler'),
    RUNNER: ('vllm_ascend.', r'(?:npu_)?model_runner(?:_v[0-9]+)?'),
    CHAT: ('vllm.', r'(?:chat_completion\.serving|serving_chat)'),
    TEXT: ('vllm.', r'(?:completion\.serving|serving_completion)'),
    CORE: ('vllm.', r'engine\.core'),
    EXECUTOR: ('vllm.', r'multiproc_executor'),
    GRAPH: ('vllm_ascend.', r'acl_graph'),
}


def role_for(fullname, roles):
    if fullname in roles:
        return fullname
    for role in roles:
        prefix, boundary = BOUNDARIES[role]
        if fullname.startswith(prefix) and re.search(r'(?:^|\.)' + boundary + '$', fullname):
            return role
    return None


def discover(module, roles):
    classes = [cls for cls in vars(module).values() if isinstance(cls, type)
               and cls.__module__ == module.__name__]
    for role in roles:
        prefix, _ = BOUNDARIES[role]
        if module.__name__.startswith(prefix) and any(declares(cls, role) for cls in classes):
            yield role


def declares(cls, role):
    name, methods = EVENTS[role]
    if role in (CORE, GRAPH):
        return cls.__name__ == name and all(callable(getattr(cls, m, None)) for m in methods)
    return set(methods) <= vars(cls).keys()


def implementation(module, role):
    name, _ = EVENTS[role]
    cls = vars(module).get(name)
    if role_for(module.__name__, {role}) and isinstance(cls, type):
        return cls
    candidates = {item for item in vars(module).values() if isinstance(item, type)
                  and item.__module__ == module.__name__ and declares(item, role)}
    if len(candidates) == 1:
        return candidates.pop()
    raise ValueError(f'{module.__name__} 无法唯一绑定 {name} 运行接口')


def owner(module, role):
    name, methods = EVENTS[role]
    cls = implementation(module, role)
    for method in methods:
        if not callable(getattr(cls, method, None)):
            raise ValueError(f'{module.__name__}.{name} 缺少 {method} 挂点')
    return cls


def fingerprint(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def hook_record(module, role, cls):
    source = sys.modules.get(cls.__module__)
    if source is None or not any(value is cls for value in vars(source).values()):
        raise ValueError(f'无法核实 {cls.__qualname__} 的定义模块 {cls.__module__}')
    name, methods = EVENTS[role]
    record = {'role': role, 'module': source.__name__, 'sha256': fingerprint(source),
              'methods': list(methods), 'class': cls.__qualname__}
    if not source.__name__.startswith(BOUNDARIES[role][0]):
        if (sys.modules.get(module.__name__) is not module or role_for(module.__name__, {role}) != role
                or vars(module).get(name) is not cls):
            raise ValueError('无法核实框架导出的实现 ' + role)
        record['exported_by'] = {'module': module.__name__, 'sha256': fingerprint(module)}
    return record


@contextmanager
def installation(*classes):
    # Restore descriptors too (especially staticmethods) if any dependent hook fails.
    snapshots = [(cls, dict(vars(cls))) for cls in classes]
    try:
        yield
    except BaseException:
        for cls, before in reversed(snapshots):
            for name in set(vars(cls)) - before.keys():
                delattr(cls, name)
            for name, previous in before.items():
                if vars(cls).get(name) is not previous:
                    setattr(cls, name, previous)
        raise


def validate_record(role, record):
    module = record.get('module')
    if not isinstance(module, str) or not module:
        raise ValueError('部署缺少实际挂点模块 ' + role)
    if not module.startswith(BOUNDARIES[role][0]):
        export = record.get('exported_by') or {}
        if (role_for(export.get('module', ''), {role}) != role
                or not re.fullmatch('[0-9a-f]{64}', export.get('sha256', ''))):
            raise ValueError('部署缺少框架导出来源 ' + role)
    if (record.get('role') != role or record.get('methods') != list(EVENTS[role][1])
            or not isinstance(record.get('class'), str) or not record['class']
            or not re.fullmatch('[0-9a-f]{64}', record.get('sha256', ''))):
        raise ValueError('部署缺少实际挂点来源 ' + role)


def required_roles(root, preparation):
    from .. import state
    frontends = {role for role in (CHAT, TEXT) if (root / ('hook-' + role + '.json')).is_file()
                 and not (root / ('unavailable-' + EVENTS[role][1][0] + '.json')).exists()
                 and not (root / ('unavailable-' + role + '.json')).exists()}
    if not frontends:
        raise ValueError('服务缺少可绑定请求身份的前端')
    roles = {INPUT, SCHEDULER, RUNNER} | frontends
    if preparation.get('parallel'):
        roles.add(EXECUTOR)
    if preparation.get('graph'):
        roles.add(GRAPH)
    if preparation.get('scheduling') == 'async':
        if state.read(root / 'async-batch.json') != {'mode':'async'}:
            raise ValueError('异步调度标志与准备回执不符')
        roles.add(CORE)
    return roles


def verify_records(root, preparation):
    from .. import state
    roles = required_roles(root, preparation)
    records = {}
    for role in sorted(roles):
        record = state.read(root / ('hook-' + role + '.json'))
        validate_record(role, record)
        records[role] = record
        if role == GRAPH and preparation['probe']['graph'].get(record['module']) != record['sha256']:
            raise ValueError('图后端与准备阶段实际观察的实现不同')
    if 'graph' in preparation:
        workers = sorted(root.glob('worker-rank*.json')) if preparation.get('parallel') else [root / 'worker.json']
        if (state.read(root / 'graph.json') != preparation['graph'] or not workers or
                any(state.read(worker)['graph'] != preparation['graph'] for worker in workers)):
            raise ValueError('图配置与实际 worker 或部署不同')
    return records
