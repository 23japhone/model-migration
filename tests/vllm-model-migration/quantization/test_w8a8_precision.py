"""Hand-computable W8A8 captures drive the existing L0 and L1 comparators."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tensor_alignment'))
import test_module_cpu as cpu


def material(test):
    fixture = cpu.ModuleCPU()
    fixture.setUp()
    test.addCleanup(fixture.doCleanups)
    return fixture


def projection(fixture, mode, fault=None):
    torch = cpu.torch
    tensor = fixture.tensor
    x = tensor(torch.tensor([[2., -1.], [0., 0.]], dtype=torch.bfloat16))
    weight = tensor(torch.tensor([[3, 1], [2, -2]], dtype=torch.int8))
    scale = tensor(torch.tensor([.25, .5], dtype=torch.bfloat16))
    bias = tensor(torch.tensor([1., -1.], dtype=torch.bfloat16))
    y = tensor(torch.tensor([[2., 1.], [1., -1.]], dtype=torch.bfloat16))
    if mode == 'static':
        codes = [[4, -2], [0, 0]]
        quant = {'operator': 'vllm.quantize.default', 'input_scale': tensor(torch.full((2,), .5)),
                 'reciprocal': tensor(torch.full((2,), 2.)), 'zero_point': tensor(torch.zeros(2))}
        scales = {'deq_scale': tensor(torch.tensor([.125, .25], dtype=torch.bfloat16))}
    else:
        codes = [[127, -64], [0, 0]]
        quant = {'operator': 'npu.npu_dynamic_quant.default',
                 'token_scale': tensor(torch.tensor([2 / 127, 0.]))}
        scales = {'token_scale': quant['token_scale'], 'deq_scale': scale}
    if fault == 'quantize':
        codes[0][0] -= 1
        actual = [1.625, .75] if mode == 'static' else [1.984375, 1.]
        y = tensor(torch.tensor([actual, [1., -1.]], dtype=torch.bfloat16))
    if fault == 'gemm':
        y = tensor(torch.full((2, 2), 7., dtype=torch.bfloat16))
    encoded = tensor(torch.tensor(codes, dtype=torch.int8))
    evidence = {'format': 'w8a8-linear-call-v1', 'mode': mode,
                'quantize': {**quant, 'input': x, 'output': encoded},
                'matmul': {**scales, 'operator': 'npu.npu_quant_matmul.default', 'input': encoded,
                           'weight': weight, 'weight_scale': scale, 'bias': bias, 'weight_layout': 'ND',
                           'output_dtype': 'bfloat16', 'output': y}}
    row = fixture.row('model.layers.0.proj', [x], {}, {}, y, {'kind':'w8a8.linear'}, 'test.Linear')
    row['w8a8'] = evidence
    return row


@unittest.skipUnless(cpu.torch, '需要 CPU PyTorch')
class W8A8Precision(unittest.TestCase):
    def test_matching_l0_for_static_and_dynamic(self):
        fixture = material(self)
        for mode in ('static', 'dynamic'):
            row = projection(fixture, mode)
            report = fixture.compare()
            self.assertEqual(report['result'], 'aligned', report)
            self.assertEqual(report['modules'][0]['basis'], 'w8a8-linear-call-v1')
            self.assertEqual(report['modules'][0]['w8a8_mode'], mode)
            fixture.rows.remove(row)

    def test_l1_distinguishes_observed_activation_and_gemm(self):
        from comparison.npu_cpu.w8a8.replay import observed_apis
        torch = cpu.torch
        thresholds = ({'float32': {'atol': 1.e-5, 'rtol': 1.e-6},
                       'bfloat16': {'atol': 1.e-5, 'rtol': .016}}, {})
        for mode in ('static', 'dynamic'):
            for fault in ('quantize', 'gemm'):
                fixture = material(self)
                row = projection(fixture, mode, fault)
                apis = observed_apis(row, thresholds, torch)
                self.assertEqual([item['boundary'] for item in apis if item['status'] == 'numeric_error'], [fault])
                self.assertEqual(fixture.compare()['result'], 'mismatch')

    def test_bad_gemm_scale_or_foreign_activation_is_uncovered(self):
        fixture = material(self)
        row = projection(fixture, 'dynamic')
        row['w8a8']['matmul']['token_scale'] = fixture.tensor(cpu.torch.ones(2))
        result = fixture.compare()
        self.assertEqual(result['result'], 'insufficient_evidence', result)
        self.assertIn('scale', result['uncovered'][0]['reason'])

    def test_w8a8_reference_cannot_run_for_another_topology(self):
        fixture = material(self)
        projection(fixture, 'static')
        fixture.size = 2
        result = fixture.compare()
        self.assertEqual(result['result'], 'insufficient_evidence', result)
        self.assertTrue(any('TP1' in row['reason'] for row in result['uncovered']))

    def test_cpu_quantizers_cover_signed_ties_saturation_and_row_scales(self):
        from comparison.npu_cpu.w8a8.math import quantize_dynamic, quantize_static
        torch = cpu.torch
        x = torch.tensor([[64., -65., .25, .75, -.75]], dtype=torch.bfloat16).double()
        codes, scale = quantize_static(x, {'input_scale':torch.tensor(.5), 'reciprocal':torch.tensor(2.),
                                          'zero_point':torch.tensor(0.)}, torch)
        self.assertEqual(codes.tolist(), [[127, -128, 0, 2, -2]])
        self.assertEqual(scale.item(), 2.)
        x = torch.tensor([[127., -63.], [63.5, -31.5]], dtype=torch.bfloat16).double()
        codes, scale = quantize_dynamic(x, torch.tensor([1., .5]), torch)
        self.assertEqual(codes.tolist(), [[127, -63], [127, -63]])
        self.assertEqual(scale.tolist(), [1., .5])

    def test_corruption_is_local_to_one_call(self):
        fixture = material(self)
        broken = projection(fixture, 'static')
        healthy = projection(fixture, 'dynamic')
        broken['module_path'] = 'model.layers.1.proj'
        Path(broken['w8a8']['matmul']['weight']['path']).write_bytes(b'invalid')
        report = fixture.compare()
        self.assertEqual(report['result'], 'insufficient_evidence')
        self.assertEqual(report['coverage']['compared_module_calls'], 1)
        self.assertEqual(report['uncovered'][0]['module_path'], broken['module_path'])
        results = {module['module_path']:module['result'] for module in report['modules']}
        self.assertEqual(results, {broken['module_path']:'not_evaluated', healthy['module_path']:'pass'})
