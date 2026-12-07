"""从客户入口补交 L0，实算 CPU Linear，再调容差复用同一份实物。"""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tensor_alignment'))
import test_customer_verdicts as customer
import test_module_cpu as cpu
from build_tensor_stage_fixture import get, put, token_bundle


def predictions_for_phase(root, quality, phase):
    npu, gpu = [token_bundle(root, quality, side) for side in ('npu', 'gpu')]
    if phase == 'decode':
        return [npu, gpu]
    bundle = get(npu)
    case, = bundle['cases']
    record = get(case['record'])
    record['raw_logits'][0].reverse()
    record['processed_probs'][0].reverse()
    record['output_token_ids'][0] = 0
    case['record'] = put(root/'prefill-token.json', record)
    review = {**get(case['review']), 'record_sha256': case['record']['sha256']}
    case['review'] = put(root/'prefill-review.json', review)
    return [put(root/'prefill-bundle.json', bundle), gpu]


@unittest.skipUnless(cpu.torch, '需要本地 CPU PyTorch')
class CustomerModuleCPU(unittest.TestCase):
    def test_qwen3_all_module_calls_from_customer_entry(self):
        from qwen3_fixture import captured
        for phase in ('prefill', 'decode'):
            with self.subTest(phase=phase):
                flow = customer.CustomerVerdicts()
                flow.setUp()
                self.addCleanup(flow.doCleanups)
                first = flow.invoke([])
                predictions = predictions_for_phase(flow.root, first['task_quality'][0]['report'], phase)
                second = flow.invoke(predictions, previous=first, tensor_only=True)
                diagnostic, = second['tensor_alignment'][0]['diagnostic_requests']
                diag = get(diagnostic)
                self.assertEqual(diag['phase'], phase)
                prefix = diag['prefix_token_ids']
                start = 0 if phase == 'prefill' else len(prefix)-1
                folder = (flow.root/'qwen3').resolve()
                folder.mkdir()
                rows, gaps = captured(folder, start, len(prefix)-start, input_ids=prefix[start:], layers=40)
                scope = {k:diag[k] for k in ('phase', 'position', 'case', 'prefix_token_ids', 'model_identity')}
                capture = put(flow.root/'qwen3.json', {**scope, 'format': 'npu-cpu-capture-v1', 'level':'L0',
                    'diagnostic_request':diagnostic, 'evidence_kind':'synthetic', 'targets':[], 'uncovered':gaps,
                    'modules':rows, 'topology':{'tp_size':1, 'devices':['0']}, 'reproduction':{'status':'reproduced',
                    'original':diag['predictions']['npu'], 'position':diag['position']}})
                result = flow.invoke([*predictions, capture], previous=second, tensor_only=True)
                case, = result['alignment_summary']['operator_tensor']['cases']
                self.assertEqual(case['result'], 'aligned', case)
                report = get(case['module_report'])
                self.assertEqual(report['coverage']['compared_module_calls'], 565)
                self.assertEqual(report['coverage']['uncovered_items'], 0)
                mlps = [m for m in report['modules'] if m['module_path'].endswith('.mlp')]
                self.assertEqual(len(mlps), 40)
                if find_spec('transformers'):
                    self.assertTrue(all(m['basis'] in ('vllm_mlp_forward', 'transformers_mlp_forward') for m in mlps))
                else:
                    self.assertTrue(all('fallback_reason' in m or m['basis'] == 'vllm_mlp_forward' for m in mlps))
                self.assertEqual({(m['module_path'], m['occurrence'], m['rank']) for m in report['modules']},
                                 {(r['module_path'], r['occurrence'], r['rank']) for r in rows})
                self.assertFalse(case['l1'])
                if phase == 'decode':
                    self.check_mlp_l1(flow, predictions, second, capture)

    def check_mlp_l1(self, flow, predictions, previous, capture):
        material = cpu.ModuleCPU()
        material.setUp()
        self.addCleanup(material.doCleanups)
        payload = get(capture)
        target = next(r for r in payload['modules'] if r['module_path'].endswith('.mlp'))
        target['output'] = material.tensor(cpu.torch.full(target['output']['shape'], 100., dtype=cpu.torch.bfloat16))
        bad = put(flow.root/'bad-mlp.json', payload)
        result = flow.invoke([*predictions, bad], previous=previous, tensor_only=True)
        case, = result['alignment_summary']['operator_tensor']['cases']
        identity = {k: target[k] for k in ('module_path', 'occurrence', 'rank', 'input_sha256')}
        self.assertEqual(case['result'], 'mismatch')
        self.assertEqual(case['failed_modules'], [identity])
        only, = case['l1']
        self.assertEqual(only['target'], identity)
        report = get(case['module_report'])
        self.assertEqual(report['coverage']['compared_module_calls'], 565)
        self.assertFalse(report['uncovered'])

    def test_failed_occurrence_only_and_recompare_on_tolerance_change(self):
        flow = customer.CustomerVerdicts()
        flow.setUp()
        self.addCleanup(flow.doCleanups)
        first = flow.invoke([])
        quality = first['task_quality'][0]['report']
        predictions = [token_bundle(flow.root, quality, side) for side in ('npu', 'gpu')]
        second = flow.invoke(predictions, previous=first, tensor_only=True)
        diagnostic, = second['tensor_alignment'][0]['diagnostic_requests']
        diag = get(diagnostic)
        material = cpu.ModuleCPU()
        material.setUp()
        self.addCleanup(material.doCleanups)
        material.linear('projection', [[7.]])
        changed = material.linear('projection', [[9.]])
        changed['occurrence'] = 1
        scope = {k: diag[k] for k in ('phase', 'position', 'case', 'prefix_token_ids', 'model_identity')}
        capture = put(flow.root/'captured.json', {**scope, 'format': 'npu-cpu-capture-v1', 'level': 'L0',
            'diagnostic_request': diagnostic, 'evidence_kind': 'synthetic', 'targets': [], 'uncovered': [],
            'modules': material.rows, 'topology': {'tp_size': 1, 'devices': ['0']},
            'reproduction': {'status': 'reproduced', 'original': diag['predictions']['npu'], 'position': diag['position']}})
        third = flow.invoke([*predictions, capture], previous=second, tensor_only=True)
        case, = third['alignment_summary']['operator_tensor']['cases']
        self.assertEqual(case['result'], 'mismatch', case)
        self.assertEqual(third['alignment_summary']['operator_tensor']['result'], 'simulated')
        self.assertEqual([r['occurrence'] for r in case['failed_modules']], [1])
        only, = case['l1']
        self.assertEqual(only['target'], case['failed_modules'][0])
        self.assertTrue(only['reason'])
        self.assertEqual(case['failed_apis'], [])
        target = only['target']
        api_name = 'NPU.npu_fusion_attention.0.forward'
        dump = put(flow.root/'scoped-dump.json', {'framework': 'pytorch', 'task': 'tensor', 'level': 'L1',
            'dump_data_dir': 'dump_tensor_data', 'data': {api_name: {
                'input_args': [{'type': 'int', 'value': 1}], 'input_kwargs': {}, 'output': [{'type': 'int', 'value': 1}]}}})
        selected = {**target, 'ordinal': 1, 'module_type': changed['module_type'], 'forward_id': 'retry-forward',
                    'dump_json': dump, 'dump_files': [], 'api_names': [api_name]}
        api_capture = put(flow.root/'apis.json', {**get(capture), 'level': 'L1', 'targets': [target], 'modules': [selected]})
        observed = flow.invoke([*predictions, capture, api_capture], previous=third, tensor_only=True)
        measured, = observed['alignment_summary']['operator_tensor']['cases']
        self.assertEqual((measured['result'], measured['failed_apis'], measured['uncovered_apis']), ('mismatch', [], []))
        api, = measured['l1']
        native = get(api['api_report'])
        self.assertEqual(native['uncovered'][0]['status'], 'unavailable_runtime')
        self.assertEqual(native['uncovered'][0]['api'], api_name)
        flow.raw['accuracy']['tensor_alignment'] = {'atol': 2, 'rtol': 0}
        fourth = flow.invoke(predictions, previous=observed, tensor_only=True)
        current, = fourth['alignment_summary']['operator_tensor']['cases']
        self.assertEqual((current['capture'], current['result'], current['l1']), (capture, 'aligned', []))
        self.assertEqual(fourth['task_quality_conclusion'], third['task_quality_conclusion'])
        self.assertEqual(fourth['token_alignment'], third['token_alignment'])
