"""将客户声明与本次普通 EvalScope 评测结果交给只读质量比较。"""
from coordination.runtime import sources
from ..invoke import execute
from . import selection


def run_one(session, baseline, work_root, index):
    key = f'quality-{index}'
    try:
        ordinary, gaps = selection.candidates(session, baseline['dataset'])
    except sources.ERRORS as error:
        ordinary, gaps = {}, [str(error)]
    if not ordinary:
        return selection.unresolved(session, key, gaps, baseline['dataset'])
    request = {'schema_version': '1.0', 'baseline': baseline, 'ordinary_sources': ordinary, 'uncovered': gaps}
    return execute(session, key, 'vllm-precision-align', request, work_root, action='quality')


def record(session, candidate, result):
    if result and result.get('report'):
        return result
    key = candidate['step']
    row = session.value['steps'][key]
    entry = {**candidate, 'status': row['status']}
    if row.get('receipt'):
        entry['stage'] = row['receipt']
    if result and result.get('quality_report'):
        entry['report'] = result['quality_report']
        if result.get('alignment_status') == 'not_evaluated':
            entry['status'] = 'not_evaluated'
        if session.previous:
            from .resume import frozen
            return frozen(session, entry)
    return entry


def compare_all(session, task, observations, supplied, work_root, guarded):
    accuracy = task['accuracy']
    baselines = accuracy.get('gpu_baselines', [])
    if not baselines and not supplied.get('intent', {}).get('accuracy'):
        return
    reports = [{'dataset': base['dataset'], 'step': f'quality-{i}', 'status': 'not_run'}
               for i, base in enumerate(baselines)]
    session.value['task_quality'] = reports
    for i, base in enumerate(baselines):
        key = reports[i]['step']
        result = guarded(session, key, lambda: run_one(session, base, work_root, i))
        reports[i] = record(session, reports[i], result)
    for i, dataset in enumerate(selection.ordinary_only(task, baselines)):
        reports.append(selection.unresolved(session, f'quality-ordinary-{i}', ['缺少该数据集的客户 GPU 基线'], dataset))
    if not reports:
        reports.append(selection.unresolved(session, 'quality-alignment', ['缺少客户 GPU 基线']))
    session.save()
    if baselines:
        from ..token_alignment import stage
        stage.compare_all(session, accuracy.get('token_alignment'), supplied, work_root, guarded)
        from ..tensor_alignment.stage import compare_all as compare_tensors
        compare_tensors(session, accuracy.get('tensor_alignment'), supplied, work_root, guarded)
