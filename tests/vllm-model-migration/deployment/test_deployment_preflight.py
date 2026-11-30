"""客户入口在准备资源前集中报告可判定的观察矛盾。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_customer_contract import SCRIPTS, customer
from coordination.runtime import sources


class DeploymentPreflightTests(unittest.TestCase):
    def test_independent_errors_before_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            task = root / 'task.json'
            context = root / 'context.json'
            task.write_text(json.dumps(customer()))
            request = root / 'register.json'
            request.write_text(json.dumps({'target': {'vllm_ascend': '1.0+empty'}}))
            observations = {'deployment': {'server_options': {'port': 8080},
                            'runtime': {'versions': {'vllm-ascend': '1.0+empty'}},
                            'registration_check': {'request': str(request)}},
                            'datasets': {'ceval': {'preparation': {'recipe': 'ceval'},
                                                   'subsets': [{'name': 'math', 'split': 'test'}]}}}
            image = 'sha256:' + 'a' * 64
            image_observation = root / 'image.json'
            image_observation.write_text(json.dumps({'image_id': image, 'server_options': ['--port', '--model']}))
            observations['image_request'] = {'source': 'registry', 'expected_image_id': image,
                                             'recipe': {'source_ref': 'local:dev'}}
            recipe = observations['deployment']
            recipe['image_observation'] = sources.ref(image_observation)
            recipe['server_options']['unsupported_switch'] = True
            recipe['sources'] = {'vllm': {'path': str(root / 'wrong/source')}}
            communication = root / 'communication.json'
            communication.write_text(json.dumps({'tensor_parallel_size': 2, 'required_env': {'EXAMPLE_COMM': 'on'}}))
            recipe['communication_requirements'] = sources.ref(communication)
            recipe['capacity_spec'] = {'allowed_tp': [2]}
            context.write_text(json.dumps({'schema_version': '1.0', 'task_source': sources.ref(task),
                               'evidence': [], 'intent': {'deployment': True, 'accuracy': True,
                               'performance': False, 'conflicts': []}, 'observations': observations}))
            out = root / 'results'
            for flags in (['--check-context'], []):
                result = subprocess.run([sys.executable, '-B', str(SCRIPTS / 'migrate.py'), '--task', str(task),
                                         '--context', str(context), '--work-root', str(out), '--run-id', 'test',
                                         *flags], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result)
                report = json.loads(result.stdout)
                self.assertEqual(report['status'], 'invalid_input')
                paths = [row['field'] for row in report['issues']]
                for suffix in ('server_options.port', 'target.vllm_ascend', 'subsets[0].split', 'recipe.source_ref',
                               'server_options.unsupported_switch', 'sources.vllm.path', 'runtime.env.EXAMPLE_COMM'):
                    self.assertTrue(any(path.endswith(suffix) for path in paths), paths)
                self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
