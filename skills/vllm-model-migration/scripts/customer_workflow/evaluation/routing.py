"""客户普通精度的后端选择、环境台账及原生目录归属。"""


def backends(task):
    return tuple(dict.fromkeys(dataset['evaluator'] for dataset in task['accuracy']['datasets']))


def delivery_supported(task):
    return backends(task) == ('evalscope',)


def environment_step(backend):
    return 'environment' if backend == 'evalscope' else 'environment-aisbench'


def catalog(task, dataset, observations):
    scoped = observations.get('datasets_by_evaluator')
    if scoped is not None:
        return scoped[dataset['evaluator']][dataset['name']]
    if len(backends(task)) != 1:
        raise ValueError('混合评测需要 observations.datasets_by_evaluator 按工具分别提供原生目录')
    return observations['datasets'][dataset['name']]


def environment(observations, backend):
    if 'evaluators' in observations:
        try:
            return observations['evaluators'][backend]
        except KeyError as error:
            raise ValueError(backend + ' 评测环境尚未就绪') from error
    return observations['evaluator']


def functional_python(observations):
    if 'evaluators' not in observations:
        return observations['evaluator']['python']
    for name in ('evalscope', 'aisbench'):
        if name in observations['evaluators']:
            return observations['evaluators'][name]['python']
    raise ValueError('功能输入观察等待可用的评测解释器')
