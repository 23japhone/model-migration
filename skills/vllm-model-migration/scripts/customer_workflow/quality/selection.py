"""依据本次普通精度阶段的具名台账绑定可读的 EvalScope 子集回执。"""
from coordination.runtime import sources


def unresolved(session, key, missing, dataset=None):
    result = {'status': 'not_evaluated', 'reason': '无法评判是否精度对齐', 'missing': missing,
              'conclusions': {'comparability': 'not_evaluated', 'precision_target': 'not_evaluated'},
              'quality_measurement_started': False, 'formal_requests': 0}
    if dataset:
        result['dataset'] = dataset
    report = session.artifact(key + '-not-evaluated', result)
    session.step(key, 'completed', receipt=report)
    return {**result, 'report': report, 'step': key}


def current_rows(value):
    entry_ref = value.get('steps', {}).get('entry', {}).get('receipt')
    if not entry_ref:
        return {}
    entry = sources.bound(entry_ref)
    if (entry.get('run_id'), entry.get('task_id')) != (value['run_id'], 'vllm-model-migration'):
        raise ValueError('普通精度总回执不属于本次任务')
    stage_ref = entry.get('stages', {}).get('precision', {}).get('receipt')
    if not stage_ref:
        return {}
    stage = sources.bound(stage_ref)
    if stage.get('task_id') != 'vllm-precision-align' or stage.get('operation') != 'run':
        raise ValueError('普通精度阶段不是本次运行阶段')
    snapshot = entry['stages']['precision']['input_snapshot']
    if sources.bound(snapshot) != stage['inputs']:
        raise ValueError('本次精度委托与阶段回执输入不同')
    return stage['tasks']['evaluations']


def prior_sources(previous):
    if not isinstance(previous, dict):
        return {}
    result = dict(previous.get('ordinary_evaluation_sources', {}))
    for key, row in current_rows(previous).items():
        if row.get('status') == 'completed' and row.get('mode') != 'reuse':
            result[key] = row.get('receipt')
    return result


def candidates(session, dataset):
    value = session.value
    environment = value.get('steps', {}).get('environment', {})
    if value.get('evalscope_environment', {}).get('invalidated') or environment.get('status', 'completed') != 'completed':
        return {}, [dataset + ' 的本次普通 EvalScope 环境未就绪，旧结果不可复用']
    jobs = {key: job for key, job in value.get('evaluation_jobs', {}).items()
            if (job['dataset'], job['evaluator']) == (dataset, 'evalscope') and job.get('subset')}
    rows = current_rows(value)
    observed, gaps = {}, []
    previous = prior_sources(session.previous) if any(row.get('mode') == 'reuse' for row in rows.values()) else {}
    owned = value.setdefault('ordinary_evaluation_sources', {})
    for key, job in jobs.items():
        subset = job['subset']
        row = rows.get(key, {})
        if row.get('mode') == 'reuse' and row.get('receipt') != previous.get(key):
            gaps.append(f'{dataset}/{subset} 的复用来源未绑定本客户任务的普通评测')
        elif row.get('status') == 'completed' and row.get('receipt'):
            owned[key] = row['receipt']
            observed[subset] = row['receipt']
        else:
            gaps.append(f'{dataset}/{subset} 缺少本次有效的普通 EvalScope 回执')
    if not jobs:
        gaps.append(dataset + ' 未匹配本次 EvalScope 普通评测数据集')
    return observed, gaps


def ordinary_only(task, baselines):
    declared = {row['dataset'] for row in baselines}
    return sorted({dataset['name'] for dataset in task['accuracy'].get('datasets', [])
                   if dataset['name'] not in declared})
