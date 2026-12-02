"""Qwen3 单卡模块参考与分页历史实物的回归。"""
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for skill in ('verify-agent', 'vllm-precision-compare'):
    sys.path.insert(0, str(next((ROOT/'skills').rglob(skill+'/SKILL.md')).parent/'scripts'))

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, '需要 CPU PyTorch')
class Qwen3Reference(unittest.TestCase):
    def test_reference_requires_single_rank_unquantized_model_and_own_head(self):
        from qwen3_fixture import Qwen3ForCausalLM
        from verification.runtime.capture.adapters.diagnostic.qwen3.capture import Capture
        from verification.runtime.capture.adapters.diagnostic.qwen3.descriptors import model_config
        root = Qwen3ForCausalLM().eval()
        config = model_config(root, {})
        self.assertEqual(config['num_hidden_layers'], 2)
        self.assertIsNone(model_config(root, {'topology':{'npu':{'tp_size':2}}}))
        root.quant_config = object()
        self.assertIsNone(model_config(root, {}))
        capture = Capture(root, config, [0])
        with self.assertRaisesRegex(ValueError, '当前模型'):
            capture.inputs(root.logits_processor, (root.model.embed_tokens, None), {})
        root.lm_head.weight = root.model.embed_tokens.weight
        with self.assertRaisesRegex(ValueError, '共享'):
            capture.inputs(root.logits_processor, (root.lm_head, None), {})

    def test_gated_activation_and_auxiliary_rope(self):
        from comparison.npu_cpu.qwen3.leaves import gated, apply_rotary
        x = torch.tensor([[1., -2., 3., 4.]], dtype=torch.bfloat16)
        gate, up = x.float().chunk(2, dim=-1)
        torch.testing.assert_close(gated(x), (torch.nn.functional.silu(gate)*up).to(x.dtype))
        q = x.reshape(1, 1, 4)
        cos, sin = torch.zeros(1, 2), torch.ones(1, 2)
        torch.testing.assert_close(apply_rotary(q, cos, sin, True), torch.tensor([[[-3., -4., 1., -2.]]]).to(x.dtype))

    def test_attention_reads_only_valid_history(self):
        from comparison.npu_cpu.qwen3.attention import causal_gqa
        q = torch.zeros((1, 20), dtype=torch.bfloat16)
        k = torch.zeros((1, 4), dtype=q.dtype)
        v = torch.ones_like(k)
        history = k.view(1, 2, 2)
        for value, expected in ((3., 2.), (7., 4.)):
            actual = causal_gqa(q, k, v, history, torch.full_like(history, value), 10, 2, 2, 2**-0.5)
            torch.testing.assert_close(actual, torch.full_like(q, expected))

    def test_paged_capture_rejects_wrong_current_slot(self):
        from verification.runtime.capture.adapters.diagnostic.qwen3.history import prefix_state
        from types import SimpleNamespace
        cache = torch.ones(2, 3, 2, 2, 2, dtype=torch.bfloat16)
        meta = SimpleNamespace(seq_lens=torch.tensor([3]), block_tables=torch.tensor([[2, 0]]),
                               slot_mapping=torch.tensor([0]), num_actual_tokens=1, causal=True)
        state = prefix_state(cache, meta, [2], lambda t: t.clone())
        self.assertEqual(state['key'].shape, (2, 2, 2))
        meta.slot_mapping[0] = 1
        with self.assertRaises(ValueError):
            prefix_state(cache, meta, [2], lambda t: t.clone())

    def test_head_first_cache_spans_discontiguous_pages(self):
        from verification.runtime.capture.adapters.diagnostic.qwen3.history import prefix_state
        from types import SimpleNamespace
        cache = torch.arange(2*3*2*3*4).reshape(2, 3, 2, 3, 4).bfloat16()
        meta = SimpleNamespace(seq_lens=torch.tensor([6]), block_tables=torch.tensor([[2, 0]]),
                               slot_mapping=torch.tensor([2]), num_actual_tokens=1, causal=True)
        state = prefix_state(cache, meta, [5], lambda t: t.clone(), heads_first=True)
        for i, side in enumerate(('key','value')):
            want = torch.cat([cache[i, 2].transpose(0,1), cache[i, 0, :, :2].transpose(0,1)])
            torch.testing.assert_close(state[side], want)
        self.assertEqual(state['page_size'], 3)

    def capture(self, start, count, **options):
        import tempfile
        from qwen3_fixture import captured
        from test_module_cpu import ModuleCPU
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        material = ModuleCPU()
        material.setUp()
        self.addCleanup(material.doCleanups)
        material.rows, material.gaps = captured(Path(tmp.name).resolve(), start, count, **options)
        if not options.get('wrong_slot'):
            self.assertFalse(material.gaps, material.gaps)
        return material

    def test_all_boundaries_in_prefill_chunk_and_decode(self):
        from comparison.npu_cpu.l0 import compare
        from comparison.npu_cpu.l0_slots import frozen_policy
        from test_module_cpu import SKILL, ref
        import json
        policy = SKILL/'assets/tensor-tolerances.json'
        source = json.loads(policy.read_bytes())
        thresholds = frozen_policy({**source,'basis':'per_tensor_dtype','source':ref(policy),
                                    'floating_overrides':{}}, source)
        for start, count in [(0, 2), (1, 1), (2, 2)]:
            with self.subTest(start=start,count=count):
                material = self.capture(start, count)
                rows = material.rows
                report, failures, gaps = compare({'modules':rows,'uncovered':[],
                    'prefix_token_ids':list(range(start+count))}, 1, thresholds, torch)
                self.assertEqual(len(report), 33)
                self.assertFalse(gaps, gaps)
                self.assertFalse(failures, failures)
                self.assertTrue(all(r['result']=='pass' and r['slots'] for r in report))
                rope = [r for r in rows if r['module_type'].endswith('.AscendRotaryEmbedding')]
                self.assertEqual(len({r['module_path'] for r in rope}),1)
                self.assertEqual(len({r['qwen3_call']['parent'] for r in rope}),2)
                self.assertEqual(len({r['buffers']['cos_sin_cache']['path'] for r in rope}),1)

    def test_missing_runtime_kv_preserves_observed_output_and_other_layers(self):
        material = self.capture(1, 1, wrong_slot=True)
        self.assertEqual(len(material.gaps), 1)
        row = next(r for r in material.rows if r['module_path'].endswith('layers.0.self_attn.attn'))
        self.assertIn('unavailable', row['kv_prefix'])
        self.assertEqual(row['output']['kind'], 'tensor')
        report = material.compare()
        self.assertEqual(report['result'], 'insufficient_evidence')
        self.assertIn('写槽', str(report['uncovered']))
        self.assertIn('model.layers.1.self_attn', [r['module_path'] for r in report['modules'] if r['result']=='pass'])

    def test_standalone_auxiliary_both_pairings_and_precision(self):
        from test_module_cpu import ModuleCPU
        from verification.runtime.capture.adapters.diagnostic.qwen3.descriptors import descriptor, type_name
        from qwen3_fixture import CFG
        typ = type('AscendApplyRotaryEmb', (), {'__module__': 'vllm_ascend.ops.rotary_embedding'})
        x = torch.linspace(-2.32, 1.41, 36).reshape(1, 3, 2, 6).bfloat16()
        cos = torch.full((3, 2), 0.71, dtype=x.dtype)
        sin = torch.full_like(cos, 0.48)
        for neox, fp32 in [(False, False), (True, True)]:
            m = ModuleCPU()
            m.setUp()
            self.addCleanup(m.doCleanups)
            mod = typ()
            mod.is_neox_style, mod.enable_fp32_compute = neox, fp32
            value = x.float() if fp32 else x
            part = value[..., :4]
            if neox:
                left, right = part.chunk(2, -1)
                rotated = torch.cat((-right, left), -1)
            else:
                rotated = torch.stack((-part[..., 1::2], part[..., ::2]), -1).flatten(-2)
            expected = torch.cat(((part*cos[0,0] + rotated*sin[0,0]).bfloat16(), x[..., 4:]), -1)
            m.row('rotary_emb.apply_rotary_emb', [m.tensor(t) for t in (x, cos, sin)], {}, {}, m.tensor(expected),
                  descriptor(mod, vars(CFG)), type_name(mod))
            report = m.compare()
            self.assertEqual(report['result'], 'aligned', report['uncovered'])

    def test_forty_layer_decode_matches_all_565_calls(self):
        material = self.capture(1, 1, layers=40)
        report = material.compare()
        self.assertEqual(report['result'], 'aligned', report['uncovered'])
        self.assertEqual(report['coverage']['compared_module_calls'], 565)
        self.assertEqual(report['coverage']['uncovered_items'], 0)

    def test_l1_root_binds_only_apis_under_observed_model_call(self):
        from threading import get_ident
        from types import SimpleNamespace
        from qwen3_fixture import Qwen3ForCausalLM, ModuleGate
        import os
        material = self.capture(1, 1)
        row = next(r for r in material.rows if r['module_path'] == '@root')
        target = {k: row[k] for k in ('rank', 'module_path', 'occurrence', 'input_sha256')}
        root = Qwen3ForCausalLM().eval()
        gate = ModuleGate({'level': 'L1', 'targets':[target]}, material.root, 0, root)
        processor = SimpleNamespace(api_parent_node={}, module_node={})
        def noop(*args):
            pass
        collector = SimpleNamespace(module_processor=processor, should_collect=noop,
                                    forward_input_data_collect=noop, forward_output_data_collect=noop)
        args = (torch.tensor([1], dtype=torch.int32), torch.tensor([1]))
        io = SimpleNamespace(args=args, kwargs={}, output=args[0])
        native = 'Module.model.Qwen3Model.forward.0'
        with gate.intercept(collector):
            gate.begin('@root', '@root', root, io)
            collector.forward_input_data_collect(native, root.model, os.getpid(), io)
            for index, parent in enumerate((native, 'Module.other.X.forward.0')):
                processor.api_parent_node[get_ident()] = parent
                api = f'Torch.add.{index}.forward'
                collector.forward_input_data_collect(api, None, os.getpid(), io)
                collector.forward_output_data_collect(api, None, os.getpid(), io)
            collector.forward_output_data_collect(native, root.model, os.getpid(), io)
            gate.end('@root', io)
        self.assertFalse(gate.errors)
        saved, = gate.rows
        self.assertEqual(saved['native_name'], native)
        self.assertEqual(saved['api_names'], ['Torch.add.0.forward'])

    def test_missing_root_callback_reported(self):
        import tempfile
        from qwen3_fixture import captured
        with tempfile.TemporaryDirectory() as tmp:
            rows, gaps = captured(Path(tmp).resolve(), 1, 1, observe_root=False)
        self.assertEqual(len(rows), 32)
        self.assertEqual([r['module_path'] for r in gaps], ['@root'])

    def test_child_output_corruption_does_not_taint_cpu_parent(self):
        material = self.capture(1, 1)
        row = next(r for r in material.rows if r['module_path'].endswith('layers.0.mlp.act_fn'))
        row['output'] = material.tensor(torch.full((1, 32), 100., dtype=torch.bfloat16))
        report = material.compare()
        self.assertEqual([r['module_path'] for r in report['failed_modules']], [row['module_path']])
        self.assertFalse(report['uncovered'])

    def test_invalid_history_and_missing_parent_link_are_local(self):
        material = self.capture(1, 1)
        attn = next(r for r in material.rows if r['module_path'].endswith('layers.0.self_attn.attn'))
        attn['kv_prefix']['slots'][0] += 1
        rope = next(r for r in material.rows if r['module_type'].endswith('.AscendRotaryEmbedding'))
        rope['qwen3_call']['parent'] += 1
        report = material.compare()
        good = {r['module_path'] for r in report['modules'] if r['result']=='pass'}
        self.assertIn('logits_processor',good)
        self.assertIn('model.layers.1.self_attn',good)
        self.assertNotIn('@root',good)
        self.assertIn('KV',str(report['uncovered']))

    def test_wrong_head_rejected_by_numeric_comparison(self):
        material = self.capture(1, 1)
        head = next(r for r in material.rows if r['module_path']=='logits_processor')
        emb = next(r for r in material.rows if r['module_path']=='model.embed_tokens')
        from test_module_cpu import input_digest
        head['args']['items'][0]['items']['weight'] = emb['parameters']['weight']
        head['input_sha256'] = input_digest(head['args'], head['kwargs'])
        report = material.compare()
        self.assertEqual([r['module_path'] for r in report['failed_modules']], ['logits_processor'])
