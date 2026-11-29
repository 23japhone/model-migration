"""客户普通精度按数据集选择工具，混用时隔离同名目录、环境与交付。"""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'skills/vllm-precision-align/skills/verify-agent-plus/scripts')]
from customer_workflow import cli, context, runner
from customer_workflow.compile import assets


class DatasetRoutingTests(unittest.TestCase):
    def setUp(self):
        self.task = {'model': {'model_name': 'm', 'path': '/model'},
                     'environment': {'container_name': 'm', 'available_npu_devices': [0]},
                     'accuracy': {'datasets': [dict(name='quiz', evaluator=backend, path='/data/' + backend,
                                                     limit=1, subset_list=['main'])
                                               for backend in ('evalscope', 'aisbench')]}}
        row = {'name': 'main', 'split': 'test', 'source_file': 'test.jsonl', 'metrics': {},
               'max_prompt_tokens': 3, 'source_columns': {'x': 'x'}}
        self.observations = {'datasets_by_evaluator': {
            d['evaluator']: {'quiz': {'preparation': {'path': d['path']}, 'subsets': [row],
                                     'aisbench_config': {'path': '/ais.py', 'sha256': 'a' * 64}}}
            for d in self.task['accuracy']['datasets']}, 'evaluators': {
                name: {'python': '/' + name, 'version': name + '-version'} for name in ('aisbench', 'evalscope')},
            'deployment': {'thinking_supported': False}}
        for backend, catalogs in self.observations['datasets_by_evaluator'].items():
            selector = ({'selector': {'name': 'acc', 'aggregation': 'mean', 'dimensions': {}}}
                        if backend == 'evalscope' else {'path': ['accuracy']})
            catalogs['quiz']['subsets'] = [{**row, 'metrics': {'accuracy': {'unit': 'ratio', 'direction': 'higher', **selector}}}]
        self.root = Path('/unused/runs')

    def test_mixed_names_and_subset_configs_reach_distinct_native_tools(self):
        from precision.contract import validate
        session = Mock(value={'resolved_deployment': {'capacity': {'max_model_len': 8195}}})
        session.artifact.side_effect = lambda key, value: {'path': '/' + key + '.json', 'sha256': 'b' * 64}
        with patch.object(assets, 'native_catalog', return_value={}):
            jobs = assets.dataset_jobs(self.task, self.observations)
        self.assertEqual([j['request']['path'] for j in jobs], ['/data/evalscope', '/data/aisbench'])
        requests = []
        for job in jobs:
            job['subset']['max_prompt_tokens'] = 3
            job.update(receipt={'path': '/manifest-' + job['id'], 'sha256': 'a' * 64}, prepared={'asset': {'path': '/p',
                       'selection': {'count': 1, 'records': [{'file': 'test.jsonl', 'row_index': 0}]}}})
            requests.append(runner.evaluation_request(session, self.task, job, self.observations, 'http://localhost'))
        for value in requests:
            validate({**value, 'deployment': {'path': '/verify.json', 'sha256': 'a' * 64}}, 'run')
        self.assertEqual([r['tasks'][0]['dataset'] for r in requests], ['dataset-0-0', 'dataset-1-0'])
        self.assertEqual([r['evaluator']['python'] for r in requests], ['/evalscope', '/aisbench'])
        self.assertEqual([r['evaluator']['backend'] for r in requests], ['evalscope', 'aisbench'])
        self.assertEqual(requests[1]['evaluator']['config']['path'], '/ais.py')
        self.assertEqual([c.args[0] for c in session.artifact.call_args_list], ['dataset-0-0-evalscope'])

    def test_aisbench_subset_references_select_their_own_native_configuration(self):
        catalog = self.observations['datasets_by_evaluator']['aisbench']['quiz']
        second = {'path': '/second.py', 'sha256': 'c' * 64}
        catalog['subsets'].append({**catalog['subsets'][0], 'name': 'second', 'aisbench_config': second})
        self.task['accuracy']['datasets'][1]['subset_list'] = ['second', 'main']
        session = Mock(value={'resolved_deployment': {'capacity': {'max_model_len': 8195}}})
        jobs = assets.dataset_jobs(self.task, self.observations, 1)
        requests = []
        for job in jobs:
            job.update(receipt={}, prepared={'asset': {'path': '/p', 'selection': {
                'count': 1, 'records': [{'file':'test.jsonl','row_index':0}]}}})
            requests.append(runner.evaluation_request(session, self.task, job, self.observations, 'http://localhost'))
        self.assertEqual([r['tasks'][0]['dataset'] for r in requests], ['dataset-1-0', 'dataset-1-1'])
        self.assertEqual([r['evaluator']['config'] for r in requests], [second, catalog['aisbench_config']])
        session.artifact.assert_not_called()

    def test_ordinary_bindings_record_backend_dataset_subset_with_entry(self):
        session = Mock(value={'steps': {'migration': {'receipt': {}}}})
        session.ready.return_value = {'deployment': {}, 'tasks': {'verify': {'receipt': {}}}}
        with patch.object(assets, 'native_catalog', return_value={}):
            jobs = assets.dataset_jobs(self.task, self.observations)
        with patch.object(runner.sources, 'bound', return_value={'endpoint': 'http://localhost'}), \
                patch.object(runner, 'execute'):
            runner.precision(session, self.task, self.observations, jobs, self.root, {})
        self.assertEqual(session.value['evaluation_jobs'], {
            'dataset-0-0': {'evaluator': 'evalscope', 'dataset': 'quiz', 'subset': 'main'},
            'dataset-1-0': {'evaluator': 'aisbench', 'dataset': 'quiz', 'subset': 'main'}})

    def test_mixed_requires_scoped_catalog_even_when_names_match(self):
        observed = {'datasets': self.observations['datasets_by_evaluator']['aisbench']}
        with self.assertRaisesRegex(ValueError, 'datasets_by_evaluator'):
            assets.dataset_jobs(self.task, observed)

    def test_evalscope_catalog_from_single_backend_context_preserves_native_identity(self):
        dataset = self.task['accuracy']['datasets'][0]
        subset = self.observations['datasets_by_evaluator']['evalscope']['quiz']['subsets']
        raw = {key: value for key, value in dataset.items() if key != 'evaluator'}
        snapshot = {'inputs': {'model': 'm', 'model_path': '/model', 'dataset': raw},
                    'evaluator_version': 'version', 'subsets': subset, 'subset_names': ['main']}
        observed = {'evaluator': {'version': 'version'}, 'model_resolution': {'request': {'path': '/model'}}}
        with patch.object(assets.sources, 'bound', return_value=snapshot):
            assets.native_catalog(self.task, dataset, {'source': {}, 'subsets': subset}, observed)
            raw['evaluator'] = 'aisbench'
            with self.assertRaisesRegex(ValueError, '数据'):
                assets.native_catalog(self.task, dataset, {'source': {}, 'subsets': subset}, observed)

    def test_failed_installation_clears_stale_environment_and_continues_other_tool_once(self):
        self.task['accuracy']['datasets'].append({**self.task['accuracy']['datasets'][0], 'name': 'other'})
        observed = {'model_resolution': {}, 'evaluator': {'python': '/stale'},
                    'evaluators': copy.deepcopy(self.observations['evaluators'])}
        session = Mock(value={})
        session.ready.return_value = None
        plan = context.installation({}, self.task)
        ok = {'python': '/ais/python', 'versions': {'ais-bench-benchmark': '2.0'}}
        with patch.object(runner.effects, 'operation', side_effect=[ValueError('missing EvalScope'), ok]) as op, \
                patch.object(runner.default_image, 'discover'):
            runner.discover(session, self.task, observed, self.root, plan)
        self.assertEqual([call.args[1] for call in op.call_args_list], ['environment', 'environment-aisbench'])
        self.assertEqual(observed['evaluators'], {'aisbench': {'python': '/ais/python', 'version': '2.0'}})
        self.assertNotIn('evaluator', observed)
        self.assertEqual(observed['asset_python'], '/ais/python')
        self.assertTrue(any(c.args[:2] == ('environment', 'blocked') for c in session.step.call_args_list))

    def test_malformed_install_result_blocks_only_its_backend(self):
        observed = {'model_resolution': {}}
        session = Mock(value={})
        broken = {'python': '/invalid', 'versions': {}}
        ok = {'python': '/ais', 'versions': {'ais-bench-benchmark': '2.0'}}
        with patch.object(runner.effects, 'evaluator', side_effect=[broken, ok]), patch.object(runner.default_image, 'discover'):
            runner.discover(session, self.task, observed, self.root)
        self.assertEqual(observed['evaluators'], {'aisbench': {'python': '/ais', 'version': '2.0'}})
        self.assertTrue(any(c.args[:2] == ('environment', 'blocked') for c in session.step.call_args_list))

    def test_stage_receives_available_job_and_blocked_sibling(self):
        session = Mock(value={'steps': {'migration': {'receipt': {}}},
                              'resolved_deployment': {'capacity': {'max_model_len': 8195}}})
        session.ready.return_value = {'deployment': {}, 'tasks': {'verify': {'receipt': {}}}}
        session.artifact.side_effect = lambda key, value: {'path': '/' + key}
        self.observations['evaluators'].pop('evalscope')
        with patch.object(assets, 'native_catalog', return_value={}):
            jobs = assets.dataset_jobs(self.task, self.observations)
        for job in jobs:
            job['subset']['max_prompt_tokens'] = 3
            job.update(receipt={'path': '/' + job['id']}, prepared={'asset': {'path': '/p',
                       'selection': {'count': 1, 'records': [{'file': 'test.jsonl', 'row_index': 0}]}}})
        with patch.object(runner.sources, 'bound', return_value={'endpoint': 'http://localhost'}), \
                patch.object(runner, 'execute') as execute:
            runner.precision(session, self.task, self.observations, jobs, self.root, {})
        precision, = [call.args[1] for call in session.artifact.call_args_list if call.args[0] == 'precision']
        blocked, ready = precision['evaluations']
        self.assertIn('blocked_reason', blocked)
        self.assertEqual(ready, {'id': 'dataset-1-0', 'request': {'path': '/dataset-1-0-evaluation'}})
        execute.assert_called_once()

    def test_one_unreadable_reuse_receipt_does_not_abort_another_backend(self):
        session = Mock(value={'steps': {'migration': {'receipt': {}}}})
        session.ready.return_value = {'deployment': {'path': '/deploy'}, 'tasks': {'verify': {'receipt': {}}}}
        session.artifact.side_effect = lambda key, value: {'path': '/' + key}
        with patch.object(assets, 'native_catalog', return_value={}):
            jobs = assets.dataset_jobs(self.task, self.observations)
        for job in jobs:
            job['receipt'] = {}
        with patch.object(runner, 'evaluation_request', return_value={'schema_version': '1.0'}), \
                patch.object(runner.sources, 'bound', side_effect=[{'endpoint': '/test'}, ValueError('digest changed')]), \
                patch.object(runner, 'execute') as execute:
            runner.precision(session, self.task, self.observations, jobs, self.root, {jobs[0]['id']: {'path': '/bad'}})
        precision, = [call.args[1] for call in session.artifact.call_args_list if call.args[0] == 'precision']
        self.assertIn('blocked_reason', precision['evaluations'][0])
        self.assertEqual(precision['evaluations'][1]['request']['path'], '/dataset-1-0-evaluation')
        execute.assert_called_once()

    def test_bad_aisbench_token_budget_cannot_block_shared_deployment(self):
        from customer_workflow.compile.generation import deployment_context
        session = Mock(value={'steps': {'dataset-0-0': {'receipt': {}}, 'dataset-1-0': {'receipt': {}}}})
        self.observations['datasets_by_evaluator']['aisbench']['quiz']['subsets'] = [
            {'name': 'main', 'split': 'test', 'source_file': 'test.jsonl', 'max_prompt_tokens': 0}]
        self.observations['model_resolution'] = {'request': {'path': '/model'}}
        with patch.object(assets, 'native_catalog', return_value={}), \
                patch.object(runner.recovery, 'asset_files'), \
                patch.object(runner, 'prepare_dataset', return_value={'status': 'completed', 'asset': {'path': '/p'}}), \
                patch.object(runner.effects, 'operation'), \
                patch('customer_workflow.evaluation.datasets.bound_subset',
                      return_value={'name':'main','max_prompt_tokens':3}):
            jobs = runner.data_jobs(session, self.task, self.observations, self.root)
        self.assertNotIn('blocked_reason', jobs[0])
        self.assertIn('blocked_reason', jobs[1])
        self.assertEqual(deployment_context(jobs, {'prompt_tokens': 1}, {'model_max_context': 9000}), 9000)

    def test_only_pure_evalscope_plans_and_completes_three_file_delivery(self):
        jobs = [{'receipt': {'path': '/dataset'}}]
        for names, supported in ((['evalscope'], True), (['aisbench'], False), (['aisbench', 'evalscope'], False)):
            task = copy.deepcopy(self.task)
            task['accuracy']['datasets'] = [{'evaluator': name, 'name': name} for name in names]
            preview = cli.plan(task, self.root)
            self.assertEqual(preview['delivery_supported'], supported)
            self.assertEqual(len(preview['deliverables']), 3 if supported else 0)
            session = Mock(value={'steps': {'entry': {'receipt': {}}}, 'resolved_deployment': {'capacity': {}}})
            session.ready.return_value = {'ok': True}
            with patch.object(runner, 'deliver', return_value={'deliverables': {}, 'manifest': {}}) as deliver:
                runner.complete(session, task, {}, {'runtime_environment': {'ready': True}}, self.root, jobs)
            self.assertEqual(deliver.called, supported)
            self.assertEqual(session.finish.call_args.args[0], 'completed' if supported else 'blocked')
