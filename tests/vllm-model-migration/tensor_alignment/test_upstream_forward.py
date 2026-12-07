"""从真实模块回调到 CPU 比较，验证标准层发现及门控 MLP 的上游前向。"""
from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_module_cpu as fixtures

torch = fixtures.torch


@unittest.skipUnless(torch, '需要本地 CPU PyTorch')
class UpstreamForward(unittest.TestCase):
    def setUp(self):
        self.material = fixtures.ModuleCPU()
        self.material.setUp()
        self.addCleanup(self.material.doCleanups)

    def capture_layer(self, layer, x):
        from qwen3_fixture import ModuleGate, rank_rows
        model = torch.nn.Module()
        model.add_module('layer', layer.eval())
        folder = self.material.root / 'layer'
        folder.mkdir()
        plan = {'level': 'L0', 'targets': []}
        gate = ModuleGate(plan, folder, 0, model)
        gate.begin('call', 'layer', layer, SimpleNamespace(args=(x,), kwargs={}))
        gate.end('call', SimpleNamespace(output=layer(x)))
        frame = {'rank': 0, 'forward_id': 'target', 'tensors': gate.rows, 'tensor_errors': gate.errors}
        self.material.rows, self.material.gaps = rank_rows(folder, frame, None, plan)

    def test_softplus_uses_actual_constructor(self):
        self.capture_layer(torch.nn.Softplus(beta=2., threshold=3.), torch.tensor([[-2., 2.]]))
        report = self.material.compare()
        self.assertEqual(report['result'], 'aligned', report['uncovered'])
        self.assertEqual(report['modules'][0]['basis'], 'torch_discovered_forward')

    def test_multichannel_prelu_uses_actual_weights(self):
        layer = torch.nn.PReLU(3)
        layer.weight.data.copy_(torch.tensor([0.1, 0.3, 0.7]))
        self.capture_layer(layer, torch.tensor([[-1., -2., -3.]]))
        report = self.material.compare()
        self.assertEqual(report['result'], 'aligned', report['uncovered'])
        self.assertEqual(report['modules'][0]['basis'], 'torch_discovered_forward')
        self.material.rows[0]['parameters'].clear()
        self.assertEqual(self.material.compare()['result'], 'insufficient_evidence')

    def test_overridden_forward_has_no_native_reference(self):
        layer = torch.nn.Softplus()
        layer.forward = lambda x: x + 4
        self.capture_layer(layer, torch.tensor([1.]))
        self.assertEqual(self.material.compare()['result'], 'insufficient_evidence')

    def capture_blocks(self):
        from qwen3_fixture import captured
        self.material.rows, self.material.gaps = captured(self.material.root, 1, 1)
        return [r for r in self.material.rows if r['module_path'].endswith('.mlp')]

    @unittest.skipUnless(find_spec('transformers'), '需要本地 Transformers 上游实现')
    def test_mlp_in_decoder_uses_same_upstream_forward(self):
        from comparison.npu_cpu.qwen3.graph import Block
        mlps = self.capture_blocks()
        with patch.object(Block, 'mlp', side_effect=ValueError('used legacy MLP')):
            report = self.material.compare()
        self.assertEqual(report['result'], 'aligned', report['uncovered'])
        rows = [r for r in report['modules'] if r['module_path'].endswith('.mlp')]
        self.assertEqual(len(rows), len(mlps))
        for row in rows:
            self.assertIn(row['basis'], ('vllm_mlp_forward', 'transformers_mlp_forward'))
            self.assertTrue(row['reference']['version'])
            self.assertTrue(row['reference']['implementation'])

    def test_bad_mlp_output_only_fails_one_call(self):
        mlp, _ = self.capture_blocks()
        mlp['output'] = self.material.tensor(torch.full((1,40), 100., dtype=torch.bfloat16))
        report = self.material.compare()
        self.assertEqual(report['failed_modules'], [{k:mlp[k] for k in ('module_path','occurrence','rank','input_sha256')}])
        self.assertFalse(report['uncovered'], report['uncovered'])

    def test_weight_layout_failure_does_not_select_another_reference(self):
        bad, good = self.capture_blocks()
        bad['upstream_mlp']['weight_order'].reverse()
        rows = {m['module_path']: m for m in self.material.compare()['modules']}
        self.assertEqual(rows[bad['module_path']]['result'], 'not_evaluated')
        self.assertEqual(rows[good['module_path']]['result'], 'pass')

    def test_active_vllm_parent_forward_is_executed(self):
        from qwen3_fixture import Qwen2MLP
        try:
            from vllm.model_executor.models.qwen2 import Qwen2MLP as InstalledMLP
        except (ImportError, OSError, RuntimeError) as error:
            self.skipTest(str(error))
        with patch.object(Qwen2MLP, 'forward', InstalledMLP.forward):
            self.capture_blocks()
        with patch('comparison.npu_cpu.upstream.transformers_mlp.skeleton', side_effect=AssertionError):
            report = self.material.compare()
        self.assertEqual(report['result'], 'aligned', report['uncovered'])
        self.assertEqual([m['basis'] for m in report['modules'] if m['module_path'].endswith('.mlp')],
                         ['vllm_mlp_forward'] * 2)

    @unittest.skipUnless(find_spec('transformers'), '需要本地 Transformers 上游实现')
    def test_transformers_reference_works_without_qwen_call_hints(self):
        mlp, _ = self.capture_blocks()
        selected = [r for r in self.material.rows if r['parent_call'].get('parent') == mlp['ordinal']]
        self.material.rows = [mlp, *selected]
        for row in self.material.rows:
            row.pop('qwen3_call')
            row['reference_hint'] = {'kind': 'unresolved'}
        mlp['upstream_mlp']['config']['model_type'] = 'llama'
        with patch('comparison.npu_cpu.upstream.providers.vllm_parent', return_value=None):
            report = self.material.compare()
        row = next(m for m in report['modules'] if m['module_path'] == mlp['module_path'])
        self.assertEqual(row['basis'], 'transformers_mlp_forward')
        self.assertIn('LlamaMLP', row['reference']['implementation'])
        self.assertEqual(row['result'], 'pass')

    def test_only_verified_legacy_capture_can_use_torch_only_fallback(self):
        legacy, generic = self.capture_blocks()
        generic['reference_hint'] = {'kind': 'unresolved'}
        missing = ModuleNotFoundError("No module named 'transformers'", name='transformers')
        with (patch('comparison.npu_cpu.upstream.providers.vllm_parent', return_value=None),
              patch('comparison.npu_cpu.upstream.transformers_mlp.skeleton', side_effect=missing)):
            rows = {m['module_path']: m for m in self.material.compare()['modules']}
        self.assertEqual(rows[legacy['module_path']]['result'], 'pass')
        self.assertEqual(rows[legacy['module_path']]['basis'], 'qwen3_same_input_cpu_v1')
        self.assertTrue(rows[legacy['module_path']]['fallback_reason'])
        self.assertEqual(rows[generic['module_path']]['result'], 'not_evaluated')

    def test_capture_without_upstream_fields_uses_legacy_modules(self):
        self.capture_blocks()
        for row in self.material.rows:
            row.pop('upstream_mlp', None)
            row.pop('parent_call')
        with patch('comparison.npu_cpu.upstream.mlp.Replay.compute', side_effect=AssertionError):
            report = self.material.compare()
        self.assertEqual(report['result'], 'aligned', report['uncovered'])
        self.assertEqual({m['basis'] for m in report['modules']}, {'qwen3_same_input_cpu_v1'})

    @unittest.skipUnless(find_spec('transformers'), '需要本地 Transformers 上游实现')
    def test_decoder_accepts_discovered_child_with_different_class_name(self):
        mlp, _ = self.capture_blocks()
        mlp['module_type'] = 'vllm.model_executor.models.qwen3.AlternateGatedMLP'
        mlp['reference_hint'] = {'kind': 'unresolved'}
        report = self.material.compare()
        self.assertEqual(report['result'], 'aligned', report['uncovered'])

    def test_duplicate_parent_ordinal_cannot_claim_sibling_weights(self):
        parent, _ = self.capture_blocks()
        self.material.rows.append({**parent, 'module_path': 'alias'})
        report = self.material.compare()
        results = {row['module_path']: row['result'] for row in report['modules']}
        self.assertEqual(results['alias'], 'not_evaluated')
        self.assertEqual(results[parent['module_path']], 'not_evaluated')
        self.assertEqual(results['model.layers.1.mlp'], 'pass')
