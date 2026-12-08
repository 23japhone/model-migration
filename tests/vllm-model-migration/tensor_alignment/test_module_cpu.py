"""用冻结的真实 PT 文件验证同一调用输入的 CPU 模块回放与 TP 通信。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

REPO = Path(__file__).resolve().parents[3]
SKILL = next((REPO / 'skills').rglob('vllm-precision-compare/SKILL.md')).parent
sys.path.insert(0, str(SKILL / 'scripts'))


def ref(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False))
    return ref(path)


def identity(node):
    if not isinstance(node, dict):
        return node
    if node['kind'] == 'tensor':
        return {k: node[k] for k in ('kind', 'dtype', 'shape', 'value_sha256')}
    items = node['items']
    return {'kind': node['kind'], 'items': (
        {k: identity(v) for k, v in items.items()} if isinstance(items, dict) else [identity(v) for v in items])}


def input_digest(args, kwargs):
    payload = json.dumps({'args': identity(args), 'kwargs': identity(kwargs)}, sort_keys=True,
                         separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@unittest.skipUnless(torch, '需要本地 CPU PyTorch')
class ModuleCPU(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.i = 0
        self.size = 1
        self.rows = []
        self.gaps = []
        self.overrides = {}

    def run_stage(self, request, request_ref):
        from comparison.npu_cpu import l0
        capture, size, thresholds = l0.validated(request)
        report = l0.numeric_report(capture, size, thresholds, torch)
        return {**report, **request, 'evidence': {'request': request_ref}}

    def tensor(self, value):
        tensor = torch.as_tensor(value).detach().contiguous().clone()
        path = self.root / f'tensor-{self.i}.pt'
        self.i += 1
        torch.save(tensor, path)
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {'kind': 'tensor', **ref(path), 'value_sha256': hashlib.sha256(raw).hexdigest(),
                'shape': list(tensor.shape), 'dtype': str(tensor.dtype).removeprefix('torch.')}

    def row(self, path, args, kwargs, state, output, hint, cls, rank=0):
        args = {'kind': 'tuple', 'items': args}
        kwargs = {'kind': 'dict', 'items': kwargs}
        row = {'module_path': path, 'rank': rank, 'forward_id': f'r{rank}-step-2',
               'module_type': cls, 'ordinal': len(self.rows), 'occurrence': 0,
               'parameters': state, 'buffers': {}, 'output': output, 'training': False,
               'reference_hint': hint, 'args': args, 'kwargs': kwargs, 'input_sha256': input_digest(args, kwargs)}
        self.rows.append(row)
        return row

    def compare(self, **annotations):
        topology = {'tp_size': self.size, 'devices': [str(i) for i in range(self.size)]}
        scope = {'position': 2, 'case': {'subset': 'main', 'sample_id': '42'}, 'phase': 'decode',
                 'model_identity': 'd' * 64, 'prefix_token_ids': [7, 2]}
        policy = SKILL / 'assets/tensor-tolerances.json'
        tolerances = {**json.loads(policy.read_text()), 'source': ref(policy), 'basis': 'per_tensor_dtype',
                      'floating_overrides': self.overrides}
        diag = write(self.root / 'diagnostic.json', {**scope, 'format': 'npu-cpu-diagnostic-request-v1',
                     'prompt_token_ids': [7], 'npu_replay': {'topology': topology}, 'tensor_tolerances': tolerances})
        cap = write(self.root / 'l0.json', {**scope, 'format': 'npu-cpu-capture-v1', 'level': 'L0',
                    'diagnostic_request': diag, 'topology': topology, 'modules': self.rows, 'uncovered': self.gaps,
                    **annotations})
        request = {'diagnostic_request': diag, 'capture': cap}
        return self.run_stage(request, write(self.root / 'request.json', request))

    def linear(self, path, output):
        return self.row(path, [], {'input': self.tensor([[2., 1.]])}, {'weight': self.tensor([[2., 3.]])},
                        self.tensor(output), {'kind': 'torch.nn.Linear', 'has_bias': False},
                        'torch.nn.modules.linear.Linear')

    def test_l0_tolerance_is_independent_of_legacy_labels(self):
        self.linear('linear', [[7.5]])
        for tolerance, expected in ((0.5, 'aligned'), (0.25, 'mismatch')):
            self.overrides = {'atol':tolerance, 'rtol':0}
            for annotations in ({}, {'evidence_kind':'runtime'}, {'evidence_kind':'synthetic'}):
                with self.subTest(atol=tolerance, label=annotations):
                    report = self.compare(**annotations)
                    self.assertEqual(report['result'], expected)
                    self.assertNotIn('evidence_kind', report)

    def test_corrupt_call_and_unknown_do_not_hide_verified_failure(self):
        a = self.linear('a', [[7.]])
        b = self.linear('b', [[9.]])
        broken = self.linear('c', [[7.]])
        Path(broken['kwargs']['items']['input']['path']).write_bytes(b'truncated')
        unknown = self.linear('d', [[33.]])
        unknown['module_type'] = 'customer.SpecialLinear'
        report = self.compare()
        self.assertEqual(report['result'], 'mismatch')
        self.assertEqual(report['failed_modules'], [{k: b[k] for k in ('module_path','occurrence','rank','input_sha256')}])
        by_path = {m['module_path']: m for m in report['modules']}
        self.assertEqual(by_path[a['module_path']]['result'], 'pass')
        error = by_path['b']['slots'][0]
        self.assertEqual((error['first_exceedance'], error['max_abs_error']), ([0, 0], 2))
        self.assertEqual({r['module_path'] for r in report['uncovered']}, {'c', 'd'})

    def test_shape_failure_and_frozen_tolerance(self):
        self.linear('shape', [7.])
        self.linear('tol', [[7.5]])
        self.overrides = {'atol': 0.75, 'rtol': 0}
        report = self.compare()
        self.assertEqual([r['module_path'] for r in report['failed_modules']], ['shape'])
        self.assertEqual(report['modules'][0]['slots'][0]['criterion'], 'structure')

    def test_norms_and_embedding_reconstruct_frozen_modules(self):
        x = torch.tensor([[3., 4.]])
        w = torch.tensor([2., 1.])
        for name in ('RMSNorm', 'LayerNorm'):
            cls = getattr(torch.nn, name)
            m = cls([2], eps=0.05)
            m.weight.data.copy_(w)
            state = {k: self.tensor(v) for k, v in m.state_dict().items()}
            hint = {'kind': 'torch.nn.' + name, 'normalized_shape': [2], 'eps': 0.05, 'elementwise_affine': True}
            if name == 'LayerNorm':
                hint['has_bias'] = True
            self.row(name, [self.tensor(x)], {}, state, self.tensor(m(x)), hint, cls.__module__ + '.' + name)
        weights = torch.tensor([[4., 3.], [8., 2.]])
        embedding = torch.nn.Embedding.from_pretrained(weights, max_norm=1.0)
        ids = torch.tensor([1, 0])
        self.row('emb', [], {'input': self.tensor(ids)}, {'weight': self.tensor(weights)}, self.tensor(embedding(ids)),
                 {'kind':'torch.nn.Embedding', 'padding_idx':None, 'max_norm':1., 'norm_type':2.,
                  'scale_grad_by_freq':False, 'sparse':False}, 'torch.nn.modules.sparse.Embedding')
        self.assertEqual(self.compare()['result'], 'aligned')

    def parallel(self, name, rank, x, weight, out, **attrs):
        kind = name + 'ParallelLinear'
        config = {'kind': 'vllm.' + kind, 'tp_rank': rank, 'tp_size': self.size, 'input_size': 2,
                  'output_size': 2, 'has_bias': False, 'skip_bias_add': False, 'return_bias': False,
                  'quant_method': 'vllm.model_executor.layers.linear.UnquantizedLinearMethod', **attrs}
        return self.row(name, [self.tensor(x)], {}, {'weight': self.tensor(weight)}, self.tensor(out), config,
                        'vllm.model_executor.layers.linear.' + kind, rank)

    def test_tp_gather_and_reduce_require_actual_rank_contributions(self):
        self.size = 2
        for rank in (0, 1):
            self.parallel('Column', rank, [[1., 2.]], [[1., 0.]] if rank == 0 else [[0., 2.]],
                          [[1., 4.]], gather_output=True)
            self.parallel('Row', rank, [[1., 2.]], [[1.],[2.]] if rank == 0 else [[3.],[4.]],
                          [[7., 10.]] if rank == 0 else [[8., 10.]], input_is_parallel=False, reduce_results=True)
        report = self.compare()
        self.assertEqual([(r['module_path'], r['rank']) for r in report['failed_modules']], [('Row', 1)])
        self.assertFalse(report['uncovered'])
        self.rows = self.rows[1:]
        report = self.compare()
        self.assertEqual(len(report['failed_modules']), 1)
        self.assertTrue(report['uncovered'])

    def test_tp_local_and_damaged_secondary_output_retain_failure(self):
        self.size = 2
        self.parallel('Column', 1, [[1., 2.]], [[0., 2.]], [[8.]], gather_output=False)
        row = self.rows[0]
        row['reference_hint'].update(has_bias=True, skip_bias_add=True, return_bias=True)
        row['parameters']['bias'] = self.tensor([5.])
        b = self.tensor([5.])
        b['sha256'] = '1' * 64
        row['output'] = {'kind': 'tuple', 'items': [row['output'], b]}
        report = self.compare()
        self.assertEqual(len(report['failed_modules']), 1)
        self.assertTrue(report['uncovered'])
        self.assertEqual(report['modules'][0]['slots'][0]['first_exceedance'], [0, 0])

    def test_missing_fp8_scale_or_wrong_input_hash_is_uncovered(self):
        row = self.linear('fp8', [[9.]])
        row['output'] = self.tensor(torch.tensor([[9.]]).to(torch.float8_e4m3fn))
        self.linear('changed', [[99.]])['input_sha256'] = 'a' * 64
        report = self.compare()
        self.assertEqual(report['result'], 'insufficient_evidence')
        self.assertFalse(report['failed_modules'])
        self.assertIn('fp8_scale', str(report['uncovered']).lower())

    def test_portable_sequential_replays_real_children_and_attributes(self):
        m = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.LeakyReLU(negative_slope=0.25),
                                torch.nn.GELU(approximate='tanh'), torch.nn.Identity())
        m[0].weight.data.copy_(torch.eye(2))
        x = torch.tensor([[-1., 2.]])
        hints = [{'has_bias': False}, {'inplace': False, 'negative_slope': 0.25},
                 {'approximate': 'tanh'}, {}]
        children = [{'name': str(i), 'module_type': type(c).__module__ + '.' + type(c).__name__,
                     'training': False, 'reference_hint': {'kind': 'torch.nn.' + type(c).__name__, **hints[i]}}
                    for i, c in enumerate(m)]
        row = self.row('seq', [self.tensor(x)], {}, {'0.weight': self.tensor(m[0].weight)}, self.tensor(m(x)),
                       {'kind': 'torch.nn.Sequential', 'children': children}, 'torch.nn.modules.container.Sequential')
        self.assertEqual(self.compare()['result'], 'aligned')
        children[2]['module_type'] = 'user.untrusted.GELU'
        self.assertEqual(self.compare()['result'], 'insufficient_evidence')
        row['reference_hint'] = {'kind': 'unresolved'}

    def test_tp_missing_rank_for_ordinary_module_prevents_complete_verdict(self):
        self.size = 2
        self.linear('block.linear', [[7.]])
        report = self.compare()
        self.assertEqual(report['result'], 'insufficient_evidence')
        self.assertTrue(any(g.get('rank') == 1 and g.get('module_path') == 'block.linear'
                            for g in report['uncovered']))

    def test_vllm_residual_returns_per_slot_errors_and_shapes(self):
        x = torch.tensor([[2., 3.]])
        residual = torch.tensor([[1., 1.]])
        values = x + residual
        w = torch.tensor([0.25, 2.])
        normal = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 0.1) * w
        self.row('norm', [self.tensor(x)], {'residual': self.tensor(residual)}, {'weight': self.tensor(w)},
                 {'kind': 'tuple', 'items': [self.tensor(normal), self.tensor(values + 1)]},
                 {'kind': 'vllm.RMSNorm', 'hidden_size': 2, 'variance_size_override': None,
                  'variance_epsilon': 0.1, 'has_weight': True}, 'vllm.model_executor.layers.layernorm.RMSNorm')
        report = self.compare()
        self.assertEqual(report['result'], 'mismatch')
        self.assertEqual([r['result'] for r in report['modules'][0]['slots']], ['pass', 'fail'])

    def test_corrupt_scalar_structure_never_serializes_reference_tensors(self):
        row = self.linear('list', [[9.]])
        self.size = 1
        row['output'] = {'kind':'tuple', 'items':[None]}
        out = self.compare()
        self.assertEqual(out['result'], 'mismatch')
        json.dumps(out)

    def test_public_cli_refuses_disk_only_capture_under_new_tolerance(self):
        import subprocess
        self.linear('m', [[8.]])
        self.assertEqual(self.compare()['result'], 'mismatch')
        original = self.root / 'diagnostic.json'
        revised = json.loads(original.read_text())
        revised['tensor_tolerances']['floating_overrides'] = {'atol': 1., 'rtol': 0.}
        request = write(self.root / 'retry.json', {'diagnostic_request': write(self.root / 'revised.json', revised),
                        'capture': ref(self.root / 'l0.json')})
        out = self.root / 'out.json'
        run = subprocess.run([sys.executable, '-B', str(SKILL / 'scripts/compare.py'), '--action', 'module-cpu',
                              '--request', request['path'], '--output', str(out)], capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('precision.py', run.stderr)
        self.assertFalse(out.exists())

    def test_native_forward_dtype_is_part_of_output_boundary(self):
        row = self.linear('native', [[7.]])
        row['output'] = self.tensor(torch.tensor([[7.]], dtype=torch.float16))
        report = self.compare()
        self.assertEqual(report['result'], 'mismatch')
        self.assertEqual(report['modules'][0]['slots'][0]['criterion'], 'structure')

    def test_worker_snapshot_and_cpu_replay_preserve_before_inplace_forward(self):
        from types import SimpleNamespace
        verify = next((REPO / 'skills').rglob('verify-agent/SKILL.md')).parent
        sys.path.insert(0, str(verify / 'scripts'))
        try:
            from verification.runtime.capture.adapters.diagnostic.gate import ModuleGate
            from verification.runtime.capture.diagnostic.seal import locate
        finally:
            sys.path.remove(str(verify / 'scripts'))
        model = torch.nn.Module()
        model.add_module('block', torch.nn.Sequential(torch.nn.LeakyReLU(0.25, inplace=True),
                                                     torch.nn.Linear(2, 1, bias=False)).eval())
        model.block[1].weight.data.copy_(torch.tensor([[2., 1.]]))
        x = torch.tensor([[-4., 1.]])
        gate = ModuleGate({'level': 'L0', 'targets': []}, self.root, 0, model)
        gate.begin('block.forward', 'block', model.block, SimpleNamespace(args=(x,), kwargs={}))
        y = model.block(x)
        gate.end('block.forward', SimpleNamespace(output=y))
        self.assertFalse(gate.errors)
        self.rows = [{**locate(gate.rows[0], self.root), 'forward_id': 'cpu-worker'}]
        self.assertEqual(x.tolist(), [[-1., 1.]])
        self.assertEqual(self.compare()['result'], 'aligned')

    def test_nonfinite_and_zero_tolerance_preserve_first_bad_coordinate(self):
        self.overrides = {'atol': 0, 'rtol': 0}
        self.linear('nonfinite', [[float('nan')]])
        self.linear('nearby', [[7.000001]])
        report = self.compare()
        self.assertEqual(len(report['failed_modules']), 2)
        first = report['modules'][0]['slots'][0]
        self.assertEqual((first['first_nonfinite'], first['nonfinite_values']['device']), ([0, 0], 'nan'))
        self.assertEqual(report['modules'][1]['slots'][0]['exceedances'], 1)

    def test_runtime_cannot_claim_module_failure_from_unbound_worker_or_reproduction(self):
        self.linear('native', [[9.]])
        self.compare()
        diag = json.loads((self.root / 'diagnostic.json').read_text())
        sample = write(self.root / 'sample.json', {**diag['case'], 'prompt_token_ids':[7], 'output_token_ids':[2,3],
                       'raw_logits': [[0.,1.],[2.,3.]], 'processed_probs': [[0.,1.],[1.,0.]]})
        diag['predictions'] = {'npu': sample}
        diag['token_alignment'] = {}
        deploy = write(self.root / 'deployed.json', {'task_id': 'verify-agent', 'operation': 'run'})
        diag['npu_replay']['native_request'] = {'measurement': {'deployment': deploy}}
        source = write(self.root / 'issued.json', diag)
        batch = json.loads((self.root / 'l0.json').read_text())
        batch.update(diagnostic_request=source, targets=[], trace_id='trace', evidence_kind='runtime',
                     prediction={'token_id':3, 'raw_logits':[2.,3.], 'processed_probs':[1.,0.]},
                     runtime_versions={'torch': 'fixture'}, forward_id=self.rows[0]['forward_id'])
        worker = write(self.root / 'worker.json', {**batch, 'format': 'npu-cpu-worker-capture-v1'})
        plan = write(self.root / 'plan.json', {k: batch[k] for k in ('level','diagnostic_request','targets','case','position')})
        receipt = write(self.root / 'sealed.json', {'tensor_bundle': worker, 'source': deploy, 'plan': plan,
                        'sample_key': diag['case']['sample_id'], 'trace_id': 'trace'})
        target = write(self.root / 'target.json', {**diag['case'], 'prompt_token_ids': [7,2], 'output_token_ids':[3],
                       'raw_logits':[[2.,3.]], 'processed_probs':[[1.,0.]]})
        actual = {'case': diag['case'], 'token_alignment': {}, 'gpu': target, 'npu': target}
        compare_req = write(self.root / 'pred-request.json', actual)
        proof = write(self.root / 'pred-report.json', {'task_id': 'vllm-precision-compare', 'operation': 'token',
                      'status': 'completed', 'validity': 'valid', 'result': 'aligned', **diag['case'],
                      'evidence': {'request': compare_req, 'gpu': target, 'npu': target}})
        batch.update(deployment=deploy, worker_capture=worker, source_receipt=receipt,
                     reproduction={'status':'reproduced', 'original':sample, 'position':diag['position'],
                                   'capture':worker, 'comparison':proof})

        def compare_row():
            request = {'diagnostic_request': source, 'capture': write(self.root / 'runtime.json', batch)}
            return self.run_stage(request, write(self.root / 'runtime-req.json', request))

        self.assertEqual(compare_row()['result'], 'mismatch')
        batch['modules'][0]['ordinal'] += 1
        with self.assertRaises(ValueError):
            compare_row()
        batch['modules'][0]['ordinal'] -= 1
        batch['reproduction']['comparison'] = write(self.root / 'other.json', {'result': 'not_reproduced'})
        with self.assertRaises((ValueError, KeyError)):
            compare_row()

    def test_unscaled_fp8_identity_uses_frozen_dtype_limits(self):
        x = self.tensor(torch.tensor([1.0]).to(torch.float8_e4m3fn))
        y = self.tensor(torch.tensor([1.125]).to(torch.float8_e4m3fn))
        x['fp8_scaled'] = y['fp8_scaled'] = False
        self.row('float8', [x], {}, {}, y, {'kind': 'torch.nn.Identity'}, 'torch.nn.modules.linear.Identity')
        result = self.compare()
        self.assertEqual(result['result'], 'aligned')
        self.assertEqual(result['modules'][0]['slots'][0]['tolerances'], {'atol': 2**-9, 'rtol': 0.125})
        self.overrides = {'atol': 0., 'rtol': 0.}
        self.assertEqual(self.compare()['result'], 'mismatch')


class ContainerMounts(unittest.TestCase):
    def test_unique_bind_and_shadowed_destination(self):
        from comparison.npu_cpu.container.execution import transport
        source = Path('/host/capture/rank0/x.pt')
        base = {'Type': 'bind', 'Source': '/host/capture', 'Destination': '/worker'}
        self.assertEqual(transport.mapped(source, [base]), '/worker/rank0/x.pt')
        overlapping = {'Type': 'bind', 'Source': '/host/capture/rank0', 'Destination': '/other'}
        shadow = {'Type': 'volume', 'Source': '/volume', 'Destination': '/worker/rank0'}
        for mounts in ([], [base, overlapping], [base, shadow]):
            with self.subTest(mounts=mounts), self.assertRaises(ValueError):
                transport.mapped(source, mounts)
