"""从首轮已核验的 EvalScope 样本交付 GPU 重放输入。"""
from pathlib import Path

from alignment.evidence import EvidenceError, bound, ref, safe, write
from alignment.process import call
from alignment.request import release_skill
from evalscope_container import job
from .bundles import DATA_ERRORS
from .selection import case_key


def replay_inputs(original, native, cases, model, protocol):
    info = original['detailed_report']
    if original['status'] != 'completed' or info.get('context_validation') != 'pass':
        raise ValueError('原始测量缺少已验证的实际请求')
    if original.get('operation') == 'quality-run':
        snapshot = str(Path(original['report_path']).parent / 'service-before.json')
        service = bound({'path': snapshot, 'sha256': info['files'][snapshot]})
        flags = service['generation']
        model_card = service.get('model', {})
    elif original.get('operation') == 'run':
        conditions = info['conditions']
        flags = conditions['server_generation']
        model_card = {'max_model_len':conditions.get('max_model_len'), 'version':conditions.get('vllm_version')}
    else:
        raise ValueError('无法定位原生 EvalScope 样本来源')
    groups = []
    for task in info['tasks']:
        subset = task['subset']
        roster = native.roster(subset)
        snapshot = task['sample_snapshot']
        if info['files'][snapshot['path']] != snapshot['sha256']:
            raise ValueError('样本快照与首轮测量不同')
        indexes = {sample_id: index for index, sample_id in zip(task['sample_ids'], roster, strict=True)}
        selected = [{'sample_id': sample_id, 'index': indexes[sample_id]}
                    for name, sample_id in cases if name == subset]
        if selected:
            groups.append({'subset': subset, 'snapshot': snapshot, 'selected': selected})
    if sum(len(group['selected']) for group in groups) != len(cases):
        raise ValueError('首轮冻结样本未覆盖本次 GPU 选题')
    return {'groups': groups, 'server_generation': flags, 'model': model, 'protocol': protocol,
            'model_card': model_card}


def render(attempt, request, original, native, cases, model, protocol):
    inputs = replay_inputs(original, native, cases, model, protocol)
    spec = original['inputs']
    evaluator = spec.get('measurement', spec)['evaluator']
    helper = release_skill('verify-agent-plus') / 'scripts/freeze_gpu_inputs.py'
    src, dest = attempt / 'render-gpu-inputs.json', attempt / 'gpu-request.json'
    write(src, {**inputs, 'quality_report_sha256': request['quality_report']['sha256']})
    argv = [evaluator['python'], '-I', '-B', str(helper), '--request', str(src), '--output', str(dest)]
    reads = [group['snapshot']['path'] for group in inputs['groups']]
    if 'runtime' in evaluator:
        reads.extend([model['root'], *attempt.iterdir()])
    with job(evaluator.get('runtime'), argv, read=reads, write=[attempt], cwd=attempt) as command:
        code, _ = call(command, 600, attempt, 'render-gpu')
    if code:
        reason = (attempt / 'render-gpu.stderr.log').read_text().strip().splitlines()
        raise ValueError(reason[-1] if reason else '实际模板未能渲染 GPU 请求')
    return ref(dest)


def render_selected(attempt, request, quality, native, pending):
    from .cpu_model import model_binding
    from .native import ordinary_replay, ordinary_requests
    evidence = quality['evidence']
    if 'ordinary_sources' not in evidence:
        model = model_binding(request, quality, native.npu)
        return render(attempt, request, bound(evidence['receipt']), native, pending, model, native.npu['protocol'])
    specs = ordinary_requests(evidence)
    frozen = None
    for index, subset in enumerate(dict.fromkeys(key[0] for key in pending)):
        spec = specs[subset]
        model = model_binding({'native_request': spec}, quality, {**native.npu, 'protocol': spec['protocol']})
        original = ordinary_replay(evidence, subset, spec)
        child = attempt / f'gpu-{index}'
        child.mkdir()
        cases = [key for key in pending if key[0] == subset]
        part = bound(render(child, request, original, native, cases, model, spec['protocol']))
        if frozen is None:
            frozen = {**part, 'cases': []}
        if any(part[k] != frozen[k] for k in ('model_identity', 'model_files', 'quality_report_sha256')):
            raise ValueError('子集 GPU 重放使用了不同的模型或质量报告')
        frozen['cases'].extend(part['cases'])
    dest = attempt / 'gpu-request.json'
    write(dest, frozen)
    return ref(dest)


def offer(attempt, request, quality, selection, native):
    pending = [case_key(row) for row in selection['cases']]
    if not pending:
        return {}
    try:
        previous = request.get('prior_token_stage')
        if previous:
            saved = issued(previous, request, pending)
            if saved:
                return {'gpu_request': saved}
        return {'gpu_request': render_selected(attempt, request, quality, native, pending)}
    except EvidenceError:
        raise
    except (*DATA_ERRORS, RuntimeError) as exc:
        return {'gpu_request_unavailable': safe(exc)}


def issued(source, request, keys):
    stage = bound(source)
    if (stage.get('task_id'), stage.get('operation'), stage.get('status')) != (
            'vllm-precision-align','token','completed'):
        raise ValueError('冻结 GPU 请求缺少有效二遍阶段回执')
    origin = stage['inputs']
    if any(origin.get(k) != request.get(k) for k in ('quality_report','native_request')):
        return None
    exported = stage.get('gpu_request')
    if not exported:
        return None
    payload = bound(exported)
    report = bound(stage['token_report'])
    if (report.get('gpu_request') == exported and report['selection'] == stage['selection']
            and report['quality_report'] == request['quality_report']
            and payload['quality_report_sha256'] == request['quality_report']['sha256']
            and [case_key(case) for case in bound(stage['selection'])['cases']] == keys
            and set(map(case_key, payload['cases'])) == set(keys)):
        return exported
    return None
