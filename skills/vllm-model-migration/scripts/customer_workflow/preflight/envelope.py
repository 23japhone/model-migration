"""分别定位上下文头、意图、安装选项和每份证据的问题。"""
from coordination.request import reference
from coordination.runtime import sources
from evalscope_installation import validate, validate_container
from migration_contracts import debug_tool_install
from .. import intent

REQUIRED = {'schema_version', 'task_source', 'intent', 'observations', 'evidence'}
OPTIONAL = {'migration_result', 'evaluation_results', 'runtime_environment', 'prompt_fields', 'decisions',
            'evalscope_install', 'evalscope_container', 'debug_tool_install', 'diagnostic_capture_deployment'}


def verify(value, task_source, defer_evidence):
    if not isinstance(value, dict):
        raise ValueError('Agent 上下文须为 JSON 对象')
    issues = []
    def issue(field, expected, actual, basis):
        issues.append(dict(field=field, expected=expected, actual=actual, basis=basis))
    for name in sorted(REQUIRED - value.keys()):
        issue(name, '必需字段', None, 'Agent 上下文契约')
    for name in sorted(value.keys() - REQUIRED - OPTIONAL):
        issue(name, '上下文支持的字段', name, '未知字段')
    if value.get('schema_version') != '1.0':
        issue('schema_version', '1.0', value.get('schema_version'), '版本不兼容')
    if value.get('task_source') != task_source:
        issue('task_source', task_source, '任务引用不一致', 'Agent 上下文不属于当前客户 task.json')
    for field, validator in [('intent', intent.validate), ('prompt_fields', intent.parameters), ('evalscope_install', validate),
                             ('evalscope_container', validate_container), ('debug_tool_install', debug_tool_install.validate), ('diagnostic_capture_deployment', reference)]:
        if field in value:
            try:
                validator(value[field])
            except (TypeError, ValueError, KeyError) as error:
                issue(field, '合法声明', type(value[field]).__name__, str(error))
    observations = value.get('observations')
    if not isinstance(observations, dict):
        issue('observations', 'JSON 对象', type(observations).__name__, '观察类型无效')
    elif 'evaluator_candidates' in observations:
        issue('observations.evaluator_candidates', 'evalscope_install', 'evaluator_candidates', '旧观察已停用')
    issues.extend(evidence_issues(value.get('evidence'), defer_evidence))
    return issues


def evidence_issues(items, defer=False):
    if not isinstance(items, list):
        return [dict(field='evidence', expected='引用列表', actual=type(items).__name__, basis='证据类型无效')]
    errors = []
    for index, item in enumerate(items):
        try:
            reference(item)
            if not defer and sources.ref(item['path']) != item:
                raise ValueError('Agent 证据文件摘要变化')
        except (OSError, TypeError, KeyError, ValueError) as error:
            errors.append(dict(field=f'evidence[{index}]', expected='可核验的路径和 SHA256',
                               actual=item.get('path') if isinstance(item, dict) else type(item).__name__, basis=str(error)))
    return errors
