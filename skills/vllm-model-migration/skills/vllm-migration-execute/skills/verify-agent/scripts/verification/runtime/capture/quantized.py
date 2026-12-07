"""把部署功能响应、已接受前向、物理 worker 及量化调用关联到同一尝试。"""
from pathlib import Path
from contextlib import contextmanager

from .aclgraph.functional import response_id
from .aclgraph.trace import accepted_tokens, dispatches
from .adapters import state
from .adapters.aclgraph.trace_events import location
from .service import verified_role
from ...evidence import read_bound, sha256, write_json
from migration_contracts import graph_mode
from migration_contracts.quantization import FLOAT_DTYPES


@contextmanager
def acceptance_window(request):
    prep = request.get('_capture_preparation', {})
    active = request['model'].get('quantization') and prep.get('status') == 'prepared'
    if not active:
        yield
        return
    marker = Path(prep['config']['path']).with_name('quantization-active')
    marker.touch(exist_ok=False)
    try:
        yield
    finally:
        marker.unlink()


class Mismatch(ValueError):
    """已观测到的运行事实与声明相反。"""


def check_inventory(worker, info, dtype):
    inv = worker['inventory']
    if not inv['resolved']:
        if inv.get('disabled'):
            raise Mismatch('运行模型关闭了量化')
        raise ValueError('缺少实际量化配置类型')
    if inv['resolved'] != info['method'] or inv['dtype'] != FLOAT_DTYPES.get(dtype):
        raise Mismatch('实际量化方法或计算 dtype 与请求不同')
    check_layers(inv['layers'], info)


def check_layers(layers, info):
    mismatch = [path for path, row in layers.items() if row['status'] == 'mismatch']
    if mismatch:
        raise Mismatch('实际层量化与声明不同：' + ', '.join(mismatch[:5]))
    targeted = {row['status'] for row in layers.values() if not row.get('declared_float')}
    if not info['layers'] and targeted == {'float'}:
        raise Mismatch('实际加载的可观察层全部使用浮点实现')
    observed = {name for row in layers.values() if row['status'] == 'quantized' for name in row['formats']}
    missing = {k for k,v in info['layers'].items() if v != 'FLOAT'} - observed
    if missing:
        raise ValueError('量化权重缺少已绑定的实际模块：' + ', '.join(sorted(missing)[:5]))


def members(root, handoff, prep, size):
    roles = {f'quant-rank{rank}' for rank in range(size)}
    if {p.stem for p in root.glob('quant-rank*.json')} != roles:
        raise ValueError('量化 worker rank 集合不完整')
    from .service import verify_sources
    verify_sources(root, prep)
    workers = [verified_role(root, handoff, prep, f'quant-rank{i}', roles) for i in range(size)]
    if size > 1:
        topology = read_bound(prep['parallel'])
        physical = {(row['physical_id'], row['visible_index']) for row in topology['devices']}
        if physical != {(w['physical_id'], w['visible_index']) for w in workers}:
            raise ValueError('量化 rank 未覆盖实际分配的全部设备')
    if [w['rank'] for w in workers] != list(range(size)) or len({w['host_pid'] for w in workers}) != size:
        raise ValueError('量化 worker rank 或进程重复')
    return workers


def bound_declaration(prep, info, workers):
    ref = prep['quantization']
    if read_bound(ref) != info or any(worker.get('declaration_sha256') != ref['sha256'] for worker in workers):
        raise ValueError('实际 worker 读取的量化声明与准备回执或请求不符')


def response_steps(root, identifier):
    http = state.read(location(root, 'responses', identifier))
    call, = http['calls']
    if not http['complete'] or http['response_id'] != identifier:
        raise ValueError('量化前向缺少完整的 HTTP 身份')
    mapping = state.read(location(root, 'externals', call['external_id']))
    folder = location(root, 'requests', mapping['internal_id'])
    if mapping != state.read(folder / 'identity.json') or mapping['external_id'] != call['external_id']:
        raise ValueError('量化调度与 HTTP 身份不同')
    if list(folder.glob('error-*.json')):
        raise ValueError('本次请求的前端、调度或 worker 记录存在错误')
    accepted = accepted_tokens(folder, call['output_ids'])
    steps = [s for s in dispatches(folder) if s['forward_id'] in accepted and s['internal_id'] == mapping['internal_id']]
    if not steps or [accepted[s['forward_id']] for s in steps] != list(range(len(accepted))):
        raise ValueError('请求没有唯一匹配的实际生成前向')
    return folder, steps


def request_graphs(graph, identifier, size, mode):
    if mode == 'eager':
        return {}
    case, = [r for r in graph['requests'] if r['response_id'] == identifier]
    if case.get('status') == 'fallback':
        raise Mismatch('实际功能请求回退到其他执行模式')
    trace = read_bound(case['trace'])
    from coordination.runtime.graph_trace import classify
    if (classify(trace, True) != 'verified' or trace['response_id'] != identifier
            or trace['tp_size'] != size or trace['requested_mode'] != mode):
        raise ValueError('量化请求缺少同一模式的图重放')
    return {(f['forward_id'],r['rank']):r['replays'] for f in trace['forwards'] for r in f['ranks']}


def rank_calls(folder, root, worker, step, graphs, mode):
    rank, fid = worker['rank'], step['forward_id']
    direct = state.read(folder / f'quant-{rank}-{fid}.json')
    if direct['step'] != step or direct['rank'] != rank or direct['pid'] != worker['pid']:
        raise ValueError('量化调用绑定到其他前向或进程')
    calls = set() if mode == 'FULL' else set(direct['calls'])
    ids = []
    for event in graphs[(fid,rank)] if mode != 'eager' else ():
        gid = event['graph_id']
        capture = event['capture']
        if Path(capture['path']) != root / ('graph-' + gid + '.json'):
            raise ValueError('捕图证据路径与图 ID 不一致')
        captured = read_bound(capture)
        if captured['graph_id'] != gid or captured.get('quant_rank') != rank:
            raise ValueError('量化捕图身份不符')
        ids.append(gid)
        calls.update(captured.get('quantized_calls', []))
    return {'rank':rank, 'forward_id':fid, 'graph_ids':ids, 'layers':sorted(calls)}


def case_proof(root, case, workers, mode, graph):
    identifier = response_id(case)
    if not isinstance(identifier, str) or not identifier:
        raise ValueError('量化验收缺少唯一有效的功能响应 ID')
    folder, steps = response_steps(root, identifier)
    graphs = request_graphs(graph, identifier, len(workers), mode)
    for step in steps:
        rows = [rank_calls(folder, root, worker, step, graphs, mode) for worker in workers]
        if all(qualified_call(row, worker) for row, worker in zip(rows, workers, strict=True)):
            return {'case_id':case['id'], 'response_id':identifier, 'response_sha256':case['response']['sha256'], 'ranks':rows}
    raise ValueError('该请求没有在同一已接受前向上覆盖所有 rank 的实际量化调用')


def qualified_call(row, worker):
    layers = worker['inventory']['layers']
    return any(layers.get(path, {}).get('status') == 'quantized' for path in row['layers'])


def record(request, handoff, cases, attempt, manifest):
    from migration_contracts.quantized_receipt import deployment
    model = request['model']
    info = model['quantization']
    command = request['service'].get('command', [])
    mode = graph_mode.declared(command) or 'eager'
    report = {'declaration':info, 'mode':mode, 'model_files':model['files'], 'run_id':manifest['run_id'],
              'deployment':deployment(request, handoff), 'cases':[], 'workers':[], 'reasons':[]}
    verdict = 'pass'
    try:
        prep = request.get('_capture_preparation')
        if not prep:
            raise ValueError('量化执行证据缺少 worker_capture；请提供量化观察适配器及输出目录')
        if prep['status'] != 'prepared':
            raise ValueError(prep['reason'])
        root = Path(prep['config']['path']).parent
        workers = members(root, handoff, prep, len(request['npu']['devices']))
        report['workers'] = workers
        bound_declaration(prep, info, workers)
        for worker in workers:
            check_inventory(worker, info, report['deployment']['dtype'])
        graph = manifest['detailed_report'].get('graph_execution', {})
        for row in cases:
            if row['required'] and row.get('response'):
                report['cases'].append(case_proof(root, row, workers, mode, graph))
        expected = {case['id'] for case in request['cases'] if case['required']}
        if not expected or {row['case_id'] for row in report['cases']} != expected:
            raise ValueError('缺少可绑定的必需功能响应')
    except Mismatch as error:
        verdict = 'fail'
        report['reasons'].append(str(error))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        verdict = 'not_evaluated'
        report['reasons'].append(str(error))
    path = attempt / 'quantization.json'
    write_json(path, {**report, 'conclusion':verdict})
    manifest['evidence']['quantization'] = str(path)
    manifest['detailed_report']['quantization_sha256'] = sha256(path)
    manifest['conclusions']['quantization'] = verdict
    return verdict
