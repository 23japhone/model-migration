"""客户接口的并发度与实际批次是两项独立证据。"""
import sys
from pathlib import Path
import unittest

SCRIPTS = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/scripts'
sys.path.insert(0, str(SCRIPTS))

from customer_workflow.compile.accuracy import task_config
from customer_workflow.compile.deployment import command
from customer_workflow.contract import normalize


class ContinuousDeploymentTests(unittest.TestCase):
    def test_options_reach_scorer_and_physical_service(self):
        job = {'dataset': {'name': 'demo', 'limit': 12}, 'catalog': {}, 'prepared': {'asset': {'path': '/data'}},
               'subset': {'name': 'test', 'split': 'test'}}
        for mode in ('eager', 'FULL', 'PIECEWISE'):
            for schedule in ('sync', 'async'):
                with self.subTest(mode=mode, schedule=schedule):
                    task = normalize({'model': {'model_name': 'demo'}, 'accuracy': {'continuous_batching': {}},
                                      'environment': {'available_npu_devices': [1, 3], 'execution_mode': mode,
                                                      'scheduling_mode': schedule}})
                    config = task_config(task, job, 'http://localhost:8000', False)
                    self.assertEqual(config['eval_batch_size'], 2)
                    argv = command(task, {}, {'runtime_model_path': '/weights', 'dtype': 'bfloat16',
                                   'max_num_seqs': 4, 'runtime': {'python': '/bin/python'}},
                                   {'devices': [1, 3], 'tensor_parallel_size': 2, 'memory_fraction': .8}, 8000, 256)
                    self.assertGreaterEqual(int(argv[argv.index('--max-num-seqs') + 1]), 2)
                    self.assertIn('--async-scheduling' if schedule == 'async' else '--no-async-scheduling', argv)
                    self.assertIn('--no-enable-prefix-caching', argv)

    def test_invalid_limits_and_default(self):
        for value in (True, {'max_in_flight': 1}, {'max_in_flight': False}, {'unrecognized': 2}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize({'model': {}, 'environment': {}, 'accuracy': {'continuous_batching': value}})
        task = normalize({'model': {}, 'environment': {}, 'accuracy': {'continuous_batching': {}}})
        self.assertEqual(task['environment']['scheduling_mode'], 'sync')
