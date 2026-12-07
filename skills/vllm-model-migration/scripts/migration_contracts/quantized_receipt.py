"""按本次声明复核量化结论、响应身份与不可变部署证据。"""
from pathlib import Path
import hashlib
import json


def bound(path, expected):
    from coordination.runtime.sources import stable_bytes
    raw = stable_bytes(path)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('量化验收回执或来源摘要不符')
    return json.loads(raw)


def original(report):
    if report.get('operation') == 'review':
        source = report['inputs']['source']
        return bound(source['path'], source['sha256'])
    return report


def required(raw):
    inputs = raw.get('inputs', {})
    model = inputs.get('model', {})
    explicit = any(arg.partition('=')[0] in ('-q', '--q', '--quantization')
                   for arg in inputs.get('service', {}).get('command', []))
    return bool(model.get('quantization') or explicit or historical_declaration(inputs))


def historical_declaration(inputs):
    """从旧的固定预检或匹配摘要的原始配置识别隐式量化。"""
    from .quantization import SIDECAR, declaration, from_files
    from model_cache import checked
    model = inputs.get('model', {})
    ref = inputs.get('handoffs', {}).get('precheck')
    if ref and Path(ref['path']).is_file():
        pre = bound(ref['path'], ref['sha256'])
        if pre['inputs'].get('model', {}).get('quantization') or declaration(pre.get('details', {}).get('model', {}).get('config', {})):
            return True
    files = model.get('files', {})
    name = model.get('config')
    if name not in files or not model.get('root'):
        return SIDECAR in files
    root = Path(model['root'])
    if not (root / name).is_file():
        return SIDECAR in files
    data = checked(root, name).read_bytes()
    if hashlib.sha256(data).hexdigest() != files[name]:
        return SIDECAR in files
    return from_files(json.loads(data), root, files) if SIDECAR in files else declaration(json.loads(data))


def check(report, expected=None):
    raw = original(report)
    model = raw.get('inputs', {}).get('model', {})
    info = model.get('quantization')
    if expected and (not info or info['method'] != expected):
        raise ValueError('量化请求缺少对应的验收声明')
    if not required(raw):
        if 'quantization' in report.get('conclusions', {}):
            raise ValueError('未声明量化的部署含有额外量化结论')
        return False
    if not info or report['conclusions'].get('quantization') != raw['conclusions'].get('quantization'):
        raise ValueError('量化验收与原部署结论不符')
    if raw['conclusions'].get('quantization') != 'pass':
        raise ValueError('部署缺少已通过的量化运行验收')
    check_proof(report, raw)
    return True


def check_proof(report, raw):
    model = raw['inputs']['model']
    path = raw['evidence']['quantization']
    digest = raw['detailed_report']['quantization_sha256']
    proof = bound(path, digest)
    if (proof['conclusion'] != 'pass' or proof['declaration'] != model['quantization'] or proof['model_files'] != model['files']
            or proof['run_id'] != raw['run_id'] or report['evidence'].get('quantization') != path):
        raise ValueError('量化证据未绑定原始模型或部署')
    handoff = bound(raw['evidence']['handoff'], raw['detailed_report']['handoff_sha256'])
    if handoff.get('quantization') != {'path':path, 'sha256':digest} or proof['deployment'] != deployment(raw['inputs'], handoff):
        raise ValueError('量化证据与部署载体、启动参数或资源交接不符')
    check_cases(raw, proof)


def deployment(request, handoff):
    from .quantization import compute_dtype
    command = request['service']['command']
    return {'resource':handoff['resource'], 'command':command, 'dtype':compute_dtype(command),
            'versions':request['runtime']['versions'], 'devices':request['npu']['devices']}


def check_cases(raw, proof):
    expected_cases = {r['id']:r['response']['sha256'] for r in raw['detailed_report']['cases'] if r['required']}
    actual = {r['case_id']:r['response_sha256'] for r in proof['cases']}
    required_ids = {row['id'] for row in raw['inputs']['cases'] if row['required']}
    if not actual or actual.keys() != required_ids or actual != expected_cases or len(proof['cases']) != len(actual):
        raise ValueError('量化证据未覆盖全部必需功能响应')
    check_topology(proof)
    cases = {row['id']:row for row in raw['detailed_report']['cases']}
    for row in proof['cases']:
        validate_case(row, cases[row['case_id']], proof['workers'], proof['mode'])
        if proof['mode'] != 'eager':
            validate_replays(row, raw['detailed_report']['graph_execution'], proof['mode'])


def validate_replays(case, graph, mode):
    from coordination.runtime.graph_trace import classify
    entry, = [r for r in graph['requests'] if r['case_id'] == case['case_id'] and r['response_id'] == case['response_id']]
    trace = bound(entry['trace']['path'], entry['trace']['sha256'])
    if (classify(trace, True) != 'verified' or trace['requested_mode'] != mode
            or trace['response_id'] != case['response_id'] or trace['tp_size'] != len(case['ranks'])):
        raise ValueError('量化图回执与原始重放轨迹不符')
    frames = {f['forward_id']:f for f in trace['forwards']}
    for rank in case['ranks']:
        validate_rank_replays(rank, frames[rank['forward_id']])


def validate_rank_replays(rank, frame):
    member, = [r for r in frame['ranks'] if r['rank'] == rank['rank']]
    events = member['replays']
    if [ev['graph_id'] for ev in events] != rank['graph_ids']:
        raise ValueError('量化图回执与实际重放序列不符')
    for event in events:
        evidence = event['capture']
        captured = bound(evidence['path'], evidence['sha256'])
        if captured['graph_id'] != event['graph_id'] or captured['quant_rank'] != rank['rank']:
            raise ValueError('量化证据与原捕图身份不符')


def check_topology(proof):
    size = len(proof['deployment']['devices'])
    workers = proof['workers']
    if [worker['rank'] for worker in workers] != list(range(size)):
        raise ValueError('量化回执缺少该拓扑的 worker 清单')
    from .graph_mode import declared
    if proof['mode'] != (declared(proof['deployment']['command']) or 'eager'):
        raise ValueError('量化回执与声明模式不符')


def validate_case(row, case, workers, mode):
    response = case['response']
    body = bound(response['path'], response['sha256'])
    if hashlib.sha256(Path(response['raw_path']).read_bytes()).hexdigest() != response['raw_sha256']:
        raise ValueError('量化回执的原始 HTTP 响应已变化')
    identifiers = {ev['id'] for ev in body['events']} if case['kind'] == 'stream' else {body['id']}
    if identifiers != {row['response_id']} or not row['response_id']:
        raise ValueError('量化回执与功能请求 ID 不符')
    if len({rank['forward_id'] for rank in row['ranks']}) != 1:
        raise ValueError('各 rank 的量化证据来自不同前向')
    for rank, worker in zip(row['ranks'], workers, strict=True):
        layers = worker['inventory']['layers']
        if (rank['rank'] != worker['rank'] or not rank['forward_id']
                or bool(rank['graph_ids']) != (mode != 'eager')
                or not any(layers.get(path, {}).get('status') == 'quantized' for path in rank['layers'])):
            raise ValueError('量化回执缺少与前向、rank 及实际实现关联的调用')
