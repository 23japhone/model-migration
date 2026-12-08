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


def functional_environment(observations, *, container_required=False):
    import sys
    evaluators = observations.get('evaluators', {})
    actual = evaluators.get('evalscope') or evaluators.get('aisbench') or observations.get('evaluator', {})
    override = observations.get('tokenizer_python')
    if 'runtime' in actual and override and override != actual['python']:
        raise ValueError('功能 tokenizer_python 与已绑定容器解释器不同')
    if container_required and 'runtime' not in actual:
        raise ValueError('功能输入模板观察等待评测环境准备完成')
    if override:
        return {**actual, 'python': override}
    return actual or {'python': sys.executable}


def observation(result, package):
    observed = {'python': result['python'], 'version': result['versions'][package]}
    if 'runtime' in result:
        observed['runtime'] = result['runtime']
    return observed
