"""客户图模式从公开任务一路绑定至正式部署命令和采集器。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/scripts'
sys.path.insert(0, str(SCRIPTS))
from customer_workflow.contract import normalize
from customer_workflow.compile.deployment import command
from customer_workflow.token_alignment.deployment import attach


class ExecutionModeTests(unittest.TestCase):
    def task(self, mode):
        return normalize({'model': {'model_name': 'demo'}, 'accuracy': {},
                          'environment': {'available_npu_devices': [0, 2], 'execution_mode': mode}})

    def command(self, task, options=None):
        recipe = {'runtime_model_path': '/weights', 'dtype': 'bfloat16', 'max_num_seqs': 4,
                  'runtime': {'python': '/bin/python'}, 'server_options': options or {}}
        allocation = {'devices': [0, 2], 'tensor_parallel_size': 2, 'memory_fraction': 0.85}
        return command(task, {}, recipe, allocation, 8000, 9000)

    def test_graph_modes_reach_command_and_capture_without_quality_baseline(self):
        for mode in ('FULL', 'PIECEWISE'):
            task = self.task(mode)
            argv = self.command(task, {'compilation_config': {'cudagraph_capture_sizes': [1, 4]}})
            self.assertNotIn('--enforce-eager', argv)
            self.assertIn('--no-async-scheduling', argv)
            self.assertEqual(argv[argv.index('--max-num-seqs') + 1], '1')
            cfg = json.loads(argv[argv.index('--compilation-config') + 1])
            self.assertEqual(cfg, {'cudagraph_mode': mode, 'cudagraph_capture_sizes': [1, 4]})
            with tempfile.TemporaryDirectory() as folder:
                req = {'npu': {'devices': [0, 2]}, 'service': {'command': argv, 'ownership': 'owned', 'docker': {'mounts': []}}}
                session = SimpleNamespace(parent=Path(folder).resolve(), value={'steps': {'allocation': {'receipt': {}}}})
                attach(session, task, req)
                self.assertEqual(req['worker_capture']['adapter'], 'msprobe_pytorch_aclgraph')

    def test_graph_budget_is_per_worker_and_can_fit_larger_shape_buckets(self):
        budget = 3 * 1024**3
        task = normalize({'model': {'model_name': 'demo'}, 'accuracy': {},
                          'environment': {'available_npu_devices': [0, 2], 'execution_mode': 'PIECEWISE',
                                          'graph_diagnostic_bytes': budget}})
        with tempfile.TemporaryDirectory() as folder:
            req = {'npu': {'devices': [0, 2]}, 'service': {'command': self.command(task),
                   'ownership': 'owned', 'docker': {'mounts': []}}}
            session = SimpleNamespace(parent=Path(folder).resolve(), value={'steps': {'allocation': {'receipt': {}}}})
            attach(session, task, req)
            self.assertEqual(req['worker_capture']['graph_diagnostic_bytes'], budget)
        for mode, value in [('FULL', 0), ('PIECEWISE', True), ('eager', budget)]:
            with self.assertRaises(ValueError):
                normalize({'model': {'model_name': 'demo'}, 'accuracy': {},
                           'environment': {'execution_mode': mode, 'graph_diagnostic_bytes': value}})

    def test_conflicting_or_unknown_modes(self):
        with self.assertRaises(ValueError):
            self.task('AUTO')
        with self.assertRaises(ValueError):
            self.command(self.task('FULL'), {'compilation_config': {'cudagraph_mode': 'PIECEWISE'}})
        with self.assertRaises(ValueError):
            self.command(self.task('FULL'), {'enable_prefix_caching': True})

    def test_legacy_task(self):
        argv = self.command(self.task(None))
        self.assertIn('--enforce-eager', argv)
        self.assertNotIn('--compilation-config', argv)

    def test_short_context_graph_freezes_same_output_budget_for_deployment_and_scoring(self):
        from customer_workflow.compile import accuracy, generation
        raw = {'model': {'model_name': 'llama'}, 'environment': {'execution_mode': 'FULL'},
               'accuracy': {'max_output_tokens': 64}}
        task = normalize(raw)
        budget = generation.output_budget(task)
        functional = {'prompt_tokens': 30, 'prompt': 'rendered', 'chat_template_kwargs': {}}
        jobs = [{'subset': {'max_prompt_tokens': 87}}]
        self.assertEqual(generation.deployment_context(jobs, functional, {'model_max_context': 8192}, budget), 151)
        self.assertEqual({row['payload']['max_tokens'] for row in generation.cases('llama', functional, budget)}, {64})
        job = {'dataset': {'name': 'gsm8k', 'limit': 1}, 'catalog': {}, 'prepared': {'asset': {'path': '/data'}},
               'subset': {'name': 'main', 'split': 'test'}}
        config = accuracy.task_config(task, job, 'http://localhost:1234', False)
        self.assertEqual(config['generation_config']['max_tokens'], budget)
        raw['accuracy']['max_output_tokens'] = 0
        with self.assertRaises(ValueError):
            normalize(raw)

    def test_official_alternate_weights_stay_bound_but_outside_running_shards(self):
        from skill_paths import skill_root
        sys.path.insert(0, str(skill_root('verify-agent') / 'scripts'))
        from verification.inputs import complete_weights
        active = 'model-00001.safetensors'
        alternate = 'original/consolidated.00.pth'
        model = {'weight_files': [active], 'files': dict.fromkeys([active, alternate, 'model.safetensors.index.json'])}
        self.assertTrue(complete_weights(model, {active, alternate}))
        self.assertFalse(complete_weights(model, {alternate}))
        self.assertFalse(complete_weights(model, {active, 'unlisted.safetensors'}))
        del model['files'][alternate]
        self.assertFalse(complete_weights(model, {active, alternate}))
