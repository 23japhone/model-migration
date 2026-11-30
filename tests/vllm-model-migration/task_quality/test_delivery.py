"""客户质量失败、成绩复用及三文件交付在同一运行中各自有独立结论。"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path.insert(0, str(ROOT / 'scripts'))
from customer_workflow import runner
from customer_workflow.quality import stage


class CustomerQualityTests(unittest.TestCase):
    def test_unavailable_baseline_keeps_other_report_and_three_file_delivery(self):
        baseline = {'evaluator': 'evalscope', 'dataset': 'gsm8k', 'scores': [{'metric': 'accuracy', 'gpu_score': 1}]}
        task = {'accuracy': {'datasets':[{'name':'gsm8k','evaluator':'evalscope'}], 'gpu_baselines': [baseline, baseline]}}
        session = Mock()
        session.value = {'steps': {'entry': {'receipt': 'base-entry'}}, 'resolved_deployment': {'capacity': {}}}
        session.ready.return_value = {'status': 'completed'}
        session.step.side_effect = lambda key, status, **details: session.value['steps'].update(
            {key: {'status': status, **details}})

        def one(*args):
            if args[-1] == 0:
                raise ValueError('原生配置缺失')
            session.step('quality-1', 'completed', receipt='quality-stage')
            return {'quality_report': 'second-score-report'}

        with patch.object(stage, 'run_one', side_effect=one):
            stage.compare_all(session, task, {}, {}, Path('/unused'), runner.guarded)
        first, second = session.value['task_quality']
        self.assertEqual(first['status'], 'blocked')
        self.assertEqual(second['report'], 'second-score-report')
        with patch.object(runner, 'pending', return_value=False), patch.object(runner, 'deliver') as deliver:
            deliver.return_value = {'deliverables': ['a','b','c'], 'manifest': 'export'}
            runner.complete(session, task, {}, {'runtime_environment': {'version': 'fixed'}},
                            Path('/unused'), [{'receipt': 'ordinary-measurement'}])
        session.finish.assert_called_once_with('completed', deliverables=['a','b','c'], export_manifest='export')

    def test_performance_only_intent_without_baselines_skips_quality_discovery(self):
        session = Mock()
        stage.compare_all(session, {'accuracy': {}}, {}, {'intent': {'accuracy': False}}, Path('/unused'), Mock())
        session.save.assert_not_called()

    def test_absent_gpu_baseline_keeps_real_three_file_publication(self):
        from customer_workflow.state import Session
        from coordination.runtime import sources
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.sources = sources
        self.work = root / 'work'
        self.task = {'accuracy':{'datasets':[{'name':'gsm8k','path':'/data/test','evaluator':'evalscope'}]},
                     'model':{'path':-1,'model_name':'my-model'},
                     'environment':{'container_name':'vllm_demo','available_npu_devices':[0]}}
        task_file = root / 'task.json'
        import json
        task_file.write_text(json.dumps(self.task))
        self.session = Session(self.work / 'customer' / 'customer-workflow', task_file, self.task, 'customer')
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from test_container_registration_continuation import ContainerRegistrationContinuationTests
        ordinary = ContainerRegistrationContinuationTests()
        ordinary.setUp()
        self.addCleanup(ordinary.doCleanups)
        entry, _ = ordinary.make_entry()
        self.session.step('entry', 'completed', receipt=entry)
        for key in ('environment', 'preparation'):
            self.session.step(key, 'completed', value={'status':'completed'})
        self.session.step('migration', 'completed', receipt=self.sources.ref(ordinary.migration_path))
        self.session.value['resolved_deployment'] = {'capacity': {
            'max_model_len':9000, 'max_num_seqs':4, 'kv_token_capacity':9000, 'runtime_metrics_available':False}}
        intent = {'intent': {'accuracy': True}}
        with patch('customer_workflow.quality.baseline_search.transport.fetch', side_effect=OSError('offline')) as net, \
             patch.object(stage, 'execute') as inference, patch.object(runner.effects, 'operation', return_value=None):
            stage.compare_all(self.session, self.task, {}, intent, self.work, runner.guarded)
            code, customer = runner.complete(self.session, self.task, {}, intent, self.work, [{'receipt': entry}])
        net.assert_not_called()
        inference.assert_not_called()
        quality = customer['task_quality'][0]
        self.assertEqual('not_evaluated', quality['status'])
        self.assertFalse(quality['quality_measurement_started'])
        self.assertTrue(quality['missing'])
        conclusion = customer['task_quality_conclusion']
        self.assertEqual('not_evaluated', conclusion['precision_target'])
        self.assertIn('客户 GPU 基线', conclusion['summary'])
        self.assertEqual(0, code)
        self.assertEqual('ready', self.sources.read(customer['export_manifest'])['status'])
        self.assertEqual({'benchmark_plan', 'accuracy_plan', 'deployment'}, set(customer['deliverables']))
        for name, ref in customer['deliverables'].items():
            self.assertEqual(name + '.json', Path(ref['path']).name)
            self.assertTrue(self.sources.bound(ref))
