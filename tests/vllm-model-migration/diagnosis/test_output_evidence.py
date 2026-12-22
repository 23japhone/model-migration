"""正常回答、输出异常的证据及有界自动定界。"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/skills/vllm-precision-align'
sys.path[:0] = [str(ROOT / path) for path in ('skills/verify-agent-plus/scripts', 'scripts',
                                             'skills/three-step-demarcation/scripts')]
from alignment import runner
from diagnosis import automatic, service
from demarcation.judge import decide
from precision import anomaly_detect, anomaly_extract


class OutputEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.profile = anomaly_detect.load_profiles(anomaly_extract._profiles_path())

    def hits(self, content):
        return anomaly_detect.detect(self.profile, {'messages': []}, {'content': content})

    def test_normal_numeric_and_structured_output(self):
        normal = [' '.join(str(2 ** i) for i in range(5, 41)), '0b' + '0' * 124 + '1000',
                  'The literal replacement character is �.', '-' * 72,
                  '{"value":"' + '你好' * 30 + '"}',
                  '正态分布的均值描述中心，方差描述离散程度。', '東京で会議があり、English notes follow.',
                  'Markdown | Quantity | Cost\n| 12 | $15 |',
                  '```python\n' + 'print("This is an expected literal.")\n' * 8 + '```']
        for text in normal:
            with self.subTest(text=text[:30]):
                self.assertNotIn('garbage_output', self.hits(text))

    def test_short_corruption_and_repetition(self):
        for text in ('ok\x01x\x02', 'answer: ����', '这是重复的完整句子。' * 12, '你好' * 20):
            with self.subTest(text=text[:30]):
                self.assertIn('garbage_output', self.hits(text))

    def test_raw_repetition_alone_requires_review(self):
        raw = decide.analyze_raw('This is a repeated sentence. ' * 12, {})
        verdict, primary = decide.decide(False, False, True, raw, {'content': 'A normal answer.'}, False)
        self.assertEqual((verdict, primary), (['INCONCLUSIVE'], 'INCONCLUSIVE'))

    def _items(self, count):
        return [{'request': {'messages': [{'role': 'user', 'content': str(i)}]}, 'sample_id': i,
                  'service': {'endpoint': 'http://localhost:8000', 'model': 'm'},
                  'anomaly_type': 'empty_tool_calls'} for i in range(count)]

    def _stage(self, items):
        return {'run_id': 'r', 'results': {'e': {'anomalies': items}},
                    'tasks': {'evaluations': {'e': {}}, 'diagnoses': {}}, 'uncovered': []}
    def test_automatic_replays_stop_after_three_unique_requests(self):
        manifest = self._stage(self._items(4))
        with patch.object(runner, 'demarcate_anomaly', return_value=(1, {})) as replay:
            with patch.object(runner, 'save'):
                runner.auto_diagnoses({}, '/tmp', '/tmp', manifest, 120, 'run')
        self.assertEqual(replay.call_count, 3)
        self.assertEqual(sum(row['status'] == 'skipped' for row in manifest['tasks']['diagnoses'].values()), 1)

    def test_duplicate_reasons_share_one_replay(self):
        item = self._items(1)[0]
        manifest = self._stage([item, {**item, 'anomaly_type': 'missing_reasoning_content'}])
        with patch.object(runner, 'demarcate_anomaly', return_value=(1, {})) as replay:
            with patch.object(runner, 'save'):
                runner.auto_diagnoses({}, '/tmp', '/tmp', manifest, 120, 'run')
        replay.assert_called_once()
        row = next(iter(manifest['tasks']['diagnoses'].values()))
        self.assertEqual(row['anomaly_indices'], [0, 1])

    def test_time_budget_limits_the_first_replay_and_defers_the_next(self):
        manifest = self._stage(self._items(2))
        with patch.object(automatic, 'monotonic', side_effect=[0, 140, 176]):
            with patch.object(runner, 'demarcate_anomaly', return_value=(1, {})) as replay:
                with patch.object(runner, 'save'):
                    runner.auto_diagnoses({}, '/tmp', '/tmp', manifest, 14400, 'run')
        replay.assert_called_once()
        self.assertEqual(replay.call_args.args[-1], 35)
        self.assertEqual(list(manifest['tasks']['diagnoses'].values())[1]['reason'], 'time_budget')

    def test_timeout_preserves_reason_and_defers_remaining_candidates(self):
        manifest = self._stage(self._items(2))
        failure = {'diagnostic': {'type': 'TimeoutExpired', 'message': '定界超时'}}
        with patch.object(runner, 'demarcate_anomaly', return_value=(1, failure)) as replay:
            with patch.object(runner, 'save'):
                runner.auto_diagnoses({}, '/tmp', '/tmp', manifest, 120, 'run')
        replay.assert_called_once()
        self.assertEqual(list(manifest['tasks']['diagnoses'].values())[1]['reason'], 'previous_timeout')

    def test_owned_cli_is_reaped_on_timeout(self):
        command = [sys.executable, '-B', '-c', 'from time import sleep; sleep(30)']
        with self.assertRaises(subprocess.TimeoutExpired):
            service._automatic_child(command, 0.05)


class CaptureEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / 'http-capture'
        self.folder.mkdir()

    def _artifact(self, name, value):
        path = self.folder / name
        path.write_text(json.dumps(value))
        return sha256(path.read_bytes()).hexdigest()

    def test_bound_capture_drives_screen_and_history_uses_same_evidence(self):
        request = self._artifact('request.bin', {'messages': [{'role': 'user', 'content': 'hello'}]})
        response = self._artifact('response.bin', {'choices': [{'finish_reason': 'stop',
            'message': {'content': '你好' * 30}}]})
        index = self._artifact('index.json', {'requests': [{'status': 200,
            'files': {'request.bin': request, 'response.bin': response}}]})
        files = {str(self.folder / name): digest for name, digest in
                 [('index.json', index), ('request.bin', request), ('response.bin', response)]}
        pred = self.root / 'predictions/m/sample-dataset.jsonl'
        pred.parent.mkdir(parents=True)
        pred.write_text(json.dumps({'id': 42, 'prediction': '你好' * 30}) + '\n')
        files[str(pred)] = sha256(pred.read_bytes()).hexdigest()
        details = {'tasks': [{'dataset': 'sample-dataset', 'model_abbr': 'm', 'output_root': str(self.root),
                              'sample_ids': [42], 'capture_required': True}], 'files': files}
        handoff = {'endpoint': 'http://localhost:8000', 'model': {'name': 'm'}}
        anomalies, screen = anomaly_extract.from_evaluation(details['tasks'], handoff, files)
        self.assertEqual(screen['tasks'][0]['checked'], 1, screen)
        self.assertEqual(anomalies[0]['observation']['response']['sha256'], response)
        self.assertEqual(anomalies[0]['sample_id'], 42)
        with patch('precision.inputs.deployment', return_value=(None, None, handoff)):
            self.assertEqual(anomaly_extract.from_history({'inputs': {'deployment': {}}}, details),
                             (anomalies, screen))
        # 原评测未固定响应摘要时，源目录即使能读也不能派发。
        del files[str(self.folder / 'response.bin')]
        anomalies, screen = anomaly_extract.from_evaluation(details['tasks'], handoff, files)
        self.assertEqual(anomalies, [])
        self.assertIn('摘要', screen['tasks'][0]['gap'])

    def test_reordered_evalscope_capture_uses_response_identity(self):
        prompt = [{'role': 'user', 'content': 'hello'}]
        normal, loop = 'normal answer', '持续重复异常。' * 12
        task = {'dataset': 'eval', 'model_abbr': 'm', 'benchmark': 'example', 'subset': 'test',
                'backend': 'evalscope', 'output_root': str(self.root), 'sample_ids': [42, 84],
                'capture_required': True}
        files = {}
        records = []
        native = []
        for index, text in ((84, loop), (42, normal)):
            tag = f'record-{index}'
            (self.folder / tag).mkdir()
            request = {'messages': prompt}
            response = {'id': tag, 'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}
            paths = {f'{tag}/request.bin': request, f'{tag}/response.bin': response}
            digests = {name: self._artifact(name, value) for name, value in paths.items()}
            records.append({'status': 200, 'files': digests})
            files.update({str(self.folder / name): digest for name, digest in digests.items()})
            native.append({'index': index, 'model': 'm', 'messages': [*prompt, {'role': 'assistant', 'content': text}],
                           'model_output': {'id': tag, 'choices': [{'stop_reason': 'stop',
                                                                   'message': {'content': text}}]}})
        files[str(self.folder / 'index.json')] = self._artifact('index.json', {'requests': records})
        path = self.root / 'evalscope/predictions/m/example_test.jsonl'
        path.parent.mkdir(parents=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in reversed(native)))
        files[str(path)] = sha256(path.read_bytes()).hexdigest()
        anomalies, outcome = anomaly_extract.from_evaluation([task], {'endpoint': 'http://localhost:8000',
                                                                      'model': {'name': 'm'}}, files)
        self.assertEqual(outcome['tasks'][0]['checked'], 2)
        self.assertEqual([row['sample_id'] for row in anomalies], [84])
