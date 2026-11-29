"""将同一份普通评测产物依次交给三个公开精度阶段。"""
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tensor_stage_cases.build_tensor_stage_fixture import STAGE, token_bundle
from . import test_ordinary_receipts as ordinary


class OrdinaryToTensorRequest(unittest.TestCase):
    def setUp(self):
        self.fixture = ordinary.OrdinaryReceiptComparison()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        model = {'root': str(self.root / 'model'), 'files': {'weight': 'a' * 64}, 'weight_files': ['weight']}
        handoff = ordinary.put(self.root / 'model-handoff.json', {'model': model})
        self.fixture.dep = ordinary.put(self.root / 'verified-deployment.json', {
            'task_id': 'verify-agent', 'status': 'completed', 'success': True, 'inputs': {'model': model},
            'evidence': {'handoff': handoff['path']}, 'detailed_report': {'handoff_sha256': handoff['sha256']}})
        self.fixture.refs = {subset: self.fixture.make_source(subset, grades)
                             for subset, grades in [('a', [1]), ('b', [0])]}
        self.fixture.ledger()

    def invoke(self, action, **inputs):
        request = ordinary.put(self.root / (action + '-input.json'), {'schema_version': '1.0', **inputs})
        result = subprocess.run([sys.executable, '-B', str(STAGE), '--action', action, '--request', request['path'],
                                 '--run-id', 'customer', '--work-root', str(self.fixture.work)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        return json.loads(result.stdout)

    def test_passing_totals_still_send_the_regressed_common_question_to_token(self):
        from customer_workflow.quality import conclusion, inputs
        from customer_workflow.token_alignment import stage
        self.fixture.refs['b'] = self.fixture.make_source('b', [0, 1])
        self.fixture.ledger()
        baseline = inputs.normalize_baseline({'dataset': 'exam', 'scores': [{
            'metric': 'accuracy', 'subset': 'b', 'gpu_score': '50%', 'max_drop': 0,
            'sample_results': [{'sample_id': 'b0', 'score': 1}, {'sample_id': 'other', 'score': 0}]}]})
        session = self.fixture.session
        quality = ordinary.stage.run_one(session, baseline, self.fixture.work, 0)
        self.assertEqual(quality['formal_requests'], 0)
        report = ordinary.sources.bound(quality['quality_report'])
        row, = conclusion.measurements(report)['scores']
        self.assertEqual(row['precision_target'], 'fail')
        self.assertEqual([item['precision_target'] for item in row['comparisons']], ['pass', 'fail'])
        self.assertIn('共同样本', conclusion.describe(row))
        token = stage.compare_one(session, {'report': quality['quality_report']}, None, {}, self.fixture.work, 'token-0')
        selected = ordinary.sources.bound(token['selection'])['cases']
        self.assertEqual([(case['subset'], case['sample_id']) for case in selected], [('b', 'b0')])

    def test_ordinary_failure_binds_same_question_and_replay_to_cpu_diagnostic(self):
        baseline = {'dataset': 'exam', 'scores': [{'metric': 'accuracy', 'subset': 'b', 'gpu_score': 1,
                                                  'sample_results': [{'sample_id': 'b0', 'score': 1}]}]}
        result = ordinary.stage.run_one(self.fixture.session, baseline, self.fixture.work, 0)
        quality = result['quality_report']
        self.assertEqual(result['formal_requests'], 0)
        self.assertEqual(ordinary.sources.bound(quality)['conclusions']['precision_target'], 'fail')
        bundles = [token_bundle(self.root, quality, device) for device in ('gpu', 'npu')]
        token = self.invoke('token', quality_report=quality, bundles=bundles,
                            token_alignment={'raw_logits': {'atol': 0.05}, 'processed_scores': {'atol': 0.001}})
        case, = ordinary.sources.bound(token['token_report'])['cases']
        self.assertEqual((case['subset'], case['sample_id'], case['first_anomalous_token']), ('b', 'b0', 2))
        self.assertNotIn('cpu_check', case)
        tensor = self.invoke('tensor', quality_report=quality, token_report=token['token_report'],
                             evidence=[], handoff='npu_cpu')
        case, = ordinary.sources.bound(tensor['tensor_report'])['cases']
        self.assertEqual(case['result'], 'awaiting_collection')
        request = ordinary.sources.bound(case['diagnostic_request'])
        self.assertEqual(request['hardware'], ['npu', 'cpu'])
        self.assertEqual(request['npu_replay']['receipt'], self.fixture.refs['b'])
