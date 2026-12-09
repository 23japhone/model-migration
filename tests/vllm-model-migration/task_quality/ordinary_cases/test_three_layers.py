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

    def test_equal_200_scores_surface_both_flip_directions_and_select_only_those_cases(self):
        from customer_workflow.quality.conclusion import summarize
        from customer_workflow.quality.inputs import normalize_baseline
        from customer_workflow.token_alignment import stage
        gpu_failures = {85, 93, 119, 125, 161, 163, 184, 187}
        npu_failures = {40, 85, 93, 119, 159, 161, 184, 187}
        self.fixture.file_row_ids = True
        self.fixture.refs = {'main': self.fixture.make_source('main', [int(i not in npu_failures) for i in range(200)])}
        self.fixture.ledger()
        session = self.fixture.session
        score = {'metric': 'accuracy', 'gpu_score': .96, 'max_drop': 0,
                 'sample_results': [{'sample_id': f'test.jsonl#{i}', 'score': int(i not in gpu_failures)}
                                    for i in range(200)]}
        for index, (policy, expected) in enumerate(((None, 'review_required'), (.009, 'fail'), (.01, 'review_required'))):
            with self.subTest(policy=policy):
                row = dict(score)
                if policy is not None:
                    row['sample_policy'] = {'max_regression_rate': policy}
                baseline = normalize_baseline({'dataset': 'exam', 'scores': [row]})
                quality = ordinary.stage.run_one(session, baseline, self.fixture.work, index)
                origin = quality['quality_report']
                report = ordinary.sources.bound(origin)
                self.assertEqual(report['conclusions']['precision_target'], expected)
                row, = report['scores']
                self.assertEqual((row['comparisons'][0]['gpu_score'], row['comparisons'][0]['npu_score']), (.96, .96))
                stats = row['comparisons'][1]['sample_agreement']
                self.assertEqual((stats['matched'], stats['unchanged'], stats['correct_to_wrong'],
                                  stats['wrong_to_correct'], stats['discordant_ratio']), (200, 196, 2, 2, .02))
                summary = summarize('completed', [{'dataset': 'exam', 'report': origin}], {}, True)
                self.assertEqual(summary['precision_target'], expected)
                for i in (40, 125, 159, 163):
                    self.assertIn(f'test.jsonl#{i}', summary['summary'])
                token = stage.compare_one(session, {'report': origin}, None, {}, self.fixture.work, f'token-{index}')
                selected = ordinary.sources.bound(token['selection'])['cases']
                self.assertEqual({(case['subset'], case['sample_id']) for case in selected},
                                 {('main', f'test.jsonl#{i}') for i in (40, 125, 159, 163)})

    def test_review_required_improvement_enters_checked_npu_replay_and_tensor_handoff(self):
        from precision.token_run.run import selection
        self.fixture.refs['b'] = self.fixture.make_source('b', [1, 0])
        self.fixture.ledger()
        baseline = {'dataset':'exam', 'scores':[{'metric':'accuracy', 'subset':'b', 'gpu_score':.5,
                    'sample_results':[{'sample_id':'b0','score':0}, {'sample_id':'b1','score':1}]}]}
        approval = ordinary.stage.run_one(self.fixture.session, baseline, self.fixture.work, 0)
        quality = approval['quality_report']
        self.assertEqual(ordinary.sources.bound(quality)['conclusions']['precision_target'], 'review_required')
        native = ordinary.sources.bound(approval['verification'])['detailed_report']['native_requests']['b']
        bundles = [token_bundle(self.root, quality, side) for side in ('gpu', 'npu')]
        token = self.invoke('token', quality_report=quality, bundles=bundles,
                            token_alignment={'raw_logits':{'atol':.05}, 'processed_scores':{'atol':.001}})
        inputs = {'quality_report':quality, 'selection':token['selection'], 'native_request':native}
        cases, _ = selection(inputs)
        improved, = [case for case in cases if case['sample_id'] == 'b0']
        self.assertEqual(improved['triggers'][0]['change'], 'wrong_to_correct')
        forged = ordinary.sources.bound(token['selection'])
        forged['cases'][0]['sample_id'] = 'bogus'
        with self.assertRaisesRegex(ValueError, '题号'):
            selection({**inputs, 'selection':ordinary.put(self.root / 'forged-selection.json', forged)})
        row, = [case for case in ordinary.sources.bound(token['token_report'])['cases'] if case['sample_id'] == 'b0']
        self.assertEqual(row['quality_reproduction'][0]['status'], 'reproduced')
        self.assertEqual(row['first_anomalous_token'], 2)
        tensor = self.invoke('tensor', quality_report=quality, token_report=token['token_report'],
                             evidence=[], handoff='npu_cpu')
        rows = ordinary.sources.bound(tensor['tensor_report'])['cases']
        row, = [case for case in rows if case['sample_id'] == 'b0']
        self.assertEqual(row['result'], 'awaiting_collection')
        self.assertEqual(ordinary.sources.bound(row['diagnostic_request'])['npu_replay']['receipt'], self.fixture.refs['b'])
