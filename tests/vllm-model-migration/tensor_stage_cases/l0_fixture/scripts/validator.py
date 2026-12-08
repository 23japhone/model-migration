"""离线采集器替身。每次调用写独立的前向、采集文件和租约。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4


def put(path, value):
    path.write_text(json.dumps(value))
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def get(ref):
    return json.loads(Path(ref['path']).read_bytes())


def snapshot(node, folder, target):
    if isinstance(node, list):
        return [snapshot(v, folder, target) for v in node]
    if not isinstance(node, dict):
        return node
    if node.get('kind') == 'tensor':
        path = Path(node['path'])
        name = node['sha256'] + path.suffix
        if not (folder/name).exists():
            shutil.copyfile(path, folder/name)
            shutil.copyfile(path, target/name)
        return {**node, 'path': str(folder/name)}
    return {k: snapshot(v, folder, target) for k, v in node.items()}


def w8a8_l1(rows, request):
    forward = get(request['l0_report'])
    origin = get(forward['capture'])
    scripts = Path(__file__).resolve().parents[5] / 'skills/vllm-model-migration/scripts'
    sys.path.insert(0, str(scripts))
    from migration_contracts.w8a8_tp import key, peer_targets
    targets = {key(row) for row in request['targets']}
    peers = peer_targets(request['targets'], forward, origin)
    allowed = {key(row) for row in peers}
    selected = [row for row in rows if key(row) in targets]
    if peers and selected:
        selected[0]['w8a8_collective_peers'] = [dict(row) for row in rows if key(row) in allowed]
    return selected, peers


def graph_proof(folder, diag, original, forward):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from graphs import trace
    source = diag['npu_replay']['original_graph_trace']
    observed = get(source)
    mode, size = observed['requested_mode'], observed['tp_size']
    capture = trace(folder, mode, original, diag['position']-1, forward, size=size)
    check = {'original':source,'observed':capture,'mode':mode,'tp_size':size,'position':diag['position'],
             'relation':'same_graph_instances'}
    return capture, check


def capture(root, folder, req, trace):
    diag = get(req['diagnostic_request'])
    src = json.loads((root/'template.json').read_bytes())
    host, target = (root/name/trace for name in ('host', 'target'))
    host.mkdir()
    target.mkdir()
    level = req['level']
    rows = snapshot(src['modules'] if level == 'L0' else src['l1_modules'], host, target)
    for row in rows:
        row['forward_id'] = trace
    original = get(diag['predictions']['npu'])
    i = diag['position'] - 1
    pred = {k: original[k][i] for k in ('raw_logits', 'processed_probs')}
    pred['token_id'] = original['output_token_ids'][i]
    one = put(folder/'token.json', {**diag['case'], 'prompt_token_ids': diag['prefix_token_ids'],
              'output_token_ids': [pred['token_id']], **{k: [pred[k]] for k in ('raw_logits', 'processed_probs')}})
    refs = {'npu': one, 'gpu': one}
    compared = put(folder/'token-request.json', {**refs, 'case': diag['case'], 'token_alignment': diag['token_alignment']})
    proof = put(folder/'token-report.json', {'task_id': 'vllm-precision-compare', 'operation': 'token',
                'status': 'completed', 'validity': 'valid', 'result': 'aligned', 'evidence': {**refs, 'request': compared}})
    scope = {k: diag[k] for k in ('model_identity','case','phase','position','prefix_token_ids')}
    if 'w8a8_mode' in diag['model']:
        scope['w8a8_mode'] = diag['model']['w8a8_mode']
        if level == 'L1' and src['topology']['tp_size'] > 1:
            rows, peers = w8a8_l1(rows, req)
            if peers:
                scope['w8a8_peers'] = peers
    plan = put(folder/'plan.json', {**req, **scope})
    doc = {**scope, 'modules': rows, 'uncovered': src['uncovered'], 'forward_id': trace, 'trace_id': trace,
           'topology': src['topology'], 'runtime_versions': {'torch': os.environ['FIXTURE_TORCH']},
           'prediction': pred, 'level': level, 'targets': req['targets'], 'diagnostic_request': req['diagnostic_request']}
    reproduction = {}
    if 'original_graph_trace' in diag['npu_replay']:
        doc['graph_trace'], reproduction['graph_equivalence'] = graph_proof(folder,diag,original,trace)
    worker = put(folder/'worker.json', {**doc, 'format': 'npu-cpu-worker-capture-v1'})
    deployment = diag['model']['deployment']
    handoff = json.loads(Path(get(deployment)['evidence']['handoff']).read_bytes())
    lease = put(folder/'lease.json', {'sample_key': scope['case']['sample_id'], 'trace_id': trace,
                'tensor_bundle': worker, 'source': deployment, 'plan': plan, 'preparation': handoff['worker_capture']['receipt']})
    return put(folder/'capture.json', {**doc, 'format': 'npu-cpu-capture-v1', 'worker_capture': worker,
               'source_receipt': lease, 'deployment': deployment, 'reproduction': {'status': 'reproduced',
               'capture': worker, 'original': diag['predictions']['npu'], 'position': diag['position'],
               'comparison': proof, **reproduction}})


def main():
    parser = argparse.ArgumentParser()
    for key in ('action','request','work-root','run-id'):
        parser.add_argument('--' + key)
    args = parser.parse_args()
    req = json.loads(Path(args.request).read_bytes())
    root = Path(os.environ['L0_FIXTURE'])
    trace = uuid4().hex
    folder = Path(args.work_root)/args.run_id/trace
    folder.mkdir(parents=True)
    template = json.loads((root/'template.json').read_bytes())
    success = (req['level'] == 'L0' or 'l1_modules' in template) and os.environ.get('NO_REPRO') != '1'
    measured = {'task_id': 'verify-agent-plus', 'operation': args.action, 'run_id': args.run_id,
                'inputs': req, 'status': 'completed' if success else 'failed', 'success': success}
    if success:
        source = capture(root, folder, req, trace)
        data = get(source)
        measured['reproduction'] = data['reproduction']
        measured['evidence'] = {'capture': source, **{k: data[k] for k in ('source_receipt','worker_capture')}}
    elif req['level'] == 'L0':
        measured['reproduction'] = {'status': 'not_reproduced'}
    else:
        measured['diagnostic'] = 'fixture has no L1 device'
    receipt = put(folder/'manifest.json', measured)
    print(json.dumps({'report_path': receipt['path']}))
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
