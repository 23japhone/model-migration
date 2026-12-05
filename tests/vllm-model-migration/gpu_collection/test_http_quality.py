"""GPU 普通评分只认同一次 HTTP、调度器、原生预测与逐题评分。"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

VERIFY = next((Path(__file__).resolve().parents[3] / 'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))


class NativeHttpQuality(unittest.TestCase):
    def setUp(self):
        self.messages = [{'role': 'user', 'content': '问题'}]
        self.http = {'path': '/v1/chat/completions', 'status': 200,
                     'request': {'model': 'demo', 'messages': self.messages, 'max_tokens': 2, 'temperature': 0},
                     'response': {'model': 'demo', 'id': 'chatcmpl-abc', 'choices': [
                         {'finish_reason': 'length', 'message': {'content': '答案'}}],
                         'usage': {'prompt_tokens': 3, 'completion_tokens': 2}}}
        self.pred = {'index': 0, 'model_output': {'id': 'chatcmpl-abc', 'model': 'demo',
                     'choices': [{'message': {'content': '答案'}}]}, 'messages': self.messages + [{'role':'assistant','content':'答案'}]}
        self.review = {'index': 0, 'messages': self.messages + [{'role':'assistant','content':'答案'}], 'sample_score': {
            'sample_id': 0, 'score': {'status': 'success', 'value': {'accuracy': 0.0}}}}
        self.scheduler = {'internal_id': 'i', 'external_id': 'chatcmpl-abc', 'prompt_ids': [1, 2, 3]}
        self.options = {'prompt_token_ids': [1, 2, 3], 'generation_config': {'temperature': 0, 'max_tokens': 2, 'n': 1, 'stream': False, 'retries': 1}}
        self.report = {'execution_summary': {'requested': 1, 'succeeded': 1, 'errored': 0, 'incomplete': False},
                       'metrics': [{'identity': {'name': 'accuracy'}, 'score': 0.0, 'categories': [
                           {'subsets': [{'name': 'main', 'score': 0.0}]}]}]}
    def check(self):
        from verification.gpu_capture.http_quality.scoring import verify_score
        return verify_score(self.http, self.pred, self.review, self.report, self.scheduler, self.options,
                            subset='main', metric='accuracy', index=0)
    def test_actual_zero_and_response_are_bound(self):
        self.assertEqual(self.check(), (0.0, 2))
    def test_unrelated_http_or_score_cannot_be_joined(self):
        paths = [('pred', ('model_output', 'id'), 'different'),
                 ('review', ('index',), 1), ('scheduler', ('external_id',), 'other'),
                 ('http', ('request', 'temperature'), 1),
                 ('scheduler', ('prompt_ids',), [9, 8, 7]),
                 ('report', ('metrics', 0, 'score'), 1)]
        for key, trail, bad in paths:
            with self.subTest(key=key, trail=trail):
                obj = getattr(self, key)
                save = deepcopy(obj)
                for name in trail[:-1]:
                    obj = obj[name]
                obj[trail[-1]] = bad
                with self.assertRaises(ValueError):
                    self.check()
                setattr(self, key, save)


    def test_fallback_runs_the_scored_forward_and_marks_missing_graph(self):
        from types import SimpleNamespace
        from verification.gpu_capture.graph.replay import observe
        context = SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name='NONE'), batch_descriptor=None)
        native = SimpleNamespace(get_forward_context=lambda:context)
        executed = []
        with observe(native, 'FULL', preserve_score_on_fallback=True) as row:
            executed.append('physical forward')
        self.assertEqual(executed, ['physical forward'])
        self.assertEqual((row['mode'], row['replays']), ('NONE', []))
        with self.assertRaises(ValueError):
            with observe(native, 'FULL'):
                self.fail('offline mode must reject fallback')

    def test_nondefault_sampling_on_http_must_match_frozen_sample(self):
        self.http['request']['top_p'] = 0.5
        with self.assertRaises(ValueError):
            self.check()
        self.options['generation_config']['top_p'] = 0.5
        self.assertEqual(self.check(), (0.0, 2))

class HttpModelFiles(unittest.TestCase):
    def setUp(self):
        from hashlib import sha256
        self.runtime = dict.fromkeys(['config.json', 'tokenizer.json', 'model.safetensors.index.json',
                                     'model-00001-of-00001.safetensors', 'modeling_demo.py'], 'a' * 64)
        inert = b'{"framework":"Pytorch","task":"text-generation"}'
        self.declared = {**self.runtime, 'configuration.json':sha256(inert).hexdigest(),
                         'README.md':'b' * 64, 'original/consolidated.00.pth':'c' * 64}

    def test_documented_packaging_files_can_be_absent(self):
        from verification.gpu_capture.http_quality.assets import validate_runtime_files
        validate_runtime_files(self.declared, self.runtime)

    def test_runtime_configuration_weights_and_code_cannot_be_omitted(self):
        from verification.gpu_capture.http_quality.assets import validate_runtime_files
        for field in self.runtime:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_runtime_files(self.declared, {k:v for k,v in self.runtime.items() if k != field})

    def test_unknown_modelscope_configuration_or_original_checkpoint_is_rejected(self):
        from verification.gpu_capture.http_quality.assets import validate_runtime_files
        for item in [{'configuration.json':'e' * 64}, {'original/weights.pth':'e' * 64}]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                validate_runtime_files({**self.declared, **item}, self.runtime)
