"""准备回执绑定正式原生 catalog，预算不消费准备前的观察值。"""
import copy
from pathlib import Path

from coordination.runtime import sources
from .. import effects, recovery
from ..compile import accuracy, assets
from .routing import environment


def reusable_request(previous, requested):
    if previous == requested:
        return True
    upgraded = {**previous, 'layout': 'evalscope'}
    if previous.get('layout', 'raw') == 'raw' and upgraded == requested:
        return False
    raise ValueError('数据准备请求或子集顺序已变化，不能复用另一项的旧回执')


def check_recipe_destination(session, job):
    if 'preparation' in job['catalog']:
        return
    request = job['request']
    previous = session.value['steps'].get(job['id'], {}).get('request')
    if previous:
        if sources.bound(previous) != request:
            raise ValueError('续接的数据准备请求已变化，请使用原请求或创建新任务')
        return
    path = Path(request['path'])
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise ValueError(f'GSM8K 数据路径已存在，请提供显式 preparation：{path}')


def catalog_request(task, job, reference, observations):
    dataset = {key: job['dataset'][key] for key in ('name', 'path', 'limit')}
    dataset['subset_list'] = [job['subset']['name']]
    args = copy.deepcopy(job['catalog'].get('dataset_args', {}))
    args.pop('local_path', None)
    args.update(eval_split=job['subset']['split'], few_shot_num=0)
    return {'model': task['model']['model_name'],
            'model_path': observations['model_resolution']['request']['path'],
            'dataset': dataset, 'dataset_manifest': reference, 'dataset_args': args}


def bound_subset(result, request, job, prepared, evaluator):
    if result['inputs'] != request or result.get('dataset_manifest') != request['dataset_manifest']:
        raise ValueError('正式原生目录未绑定本次准备回执或请求')
    root = prepared['asset']['path']
    if result['local_path'] != root or result['evaluator_version'] != evaluator['version']:
        raise ValueError('正式原生目录的数据根或评测版本不同')
    assets.catalog_files(root, result['data_files'])
    name = job['subset']['name']
    if result['subset_names'] != [name] or len(result['subsets']) != 1:
        raise ValueError('正式目录必须覆盖本项唯一子集')
    subset = result['subsets'][0]
    if subset['name'] != name or subset['split'] != job['subset']['split']:
        raise ValueError('正式原生目录的子集或 split 不一致')
    length = subset['max_prompt_tokens']
    if type(length) is not int or length < 1:
        raise ValueError('正式目录缺少真实 token 长度')
    return {**job['subset'], 'max_prompt_tokens': length}


def bind_prepared(session, task, job, prepared, observations, work_root):
    recovery.asset_files(prepared['asset'])
    reference = session.value['steps'][job['id']]['receipt']
    values = {'prepared': prepared, 'receipt': reference}
    if job['dataset']['evaluator'] != 'evalscope':
        accuracy.context_tokens([job])
        return values
    request = catalog_request(task, job, reference, observations)
    evaluator = environment(observations, 'evalscope')
    if 'runtime' in evaluator:
        request.update(runtime=evaluator['runtime'], evaluator_python=evaluator['python'])
    result = effects.operation(session, job['id'] + '-catalog', 'verify-agent-plus', request, work_root,
                               python=None if 'runtime' in evaluator else evaluator['python'], entry='catalog.py')
    values['subset'] = bound_subset(result, request, job, prepared, evaluator)
    return values
