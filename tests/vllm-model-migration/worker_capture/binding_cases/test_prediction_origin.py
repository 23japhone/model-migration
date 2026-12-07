"""验证同 Token 的相邻前向仍须交付各自产生的数值。"""
from pathlib import Path
import struct
import sys
import tempfile
import unittest

VERIFY = next((Path(__file__).resolve().parents[4] / 'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))

from verification.runtime.capture.adapters import state, worker
from verification.runtime.capture.generation.token_prediction import prediction, verify_forward


class PredictionOriginTests(unittest.TestCase):
    def test_end_without_explicit_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            frame = dict(forward_id='f', internal_id='r', batch_row=0, rank=0)
            state.write(folder / 'f.json', frame)
            for status in ({}, {'status': 'failed'}):
                state.write(folder / 'end-f.json', {**frame, **status})
                with self.subTest(status=status), self.assertRaises(ValueError):
                    verify_forward(folder, {'capture_protocol': 2}, frame, {'internal_id':'r'})

    def test_swapped_raw_reference_with_repeated_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            frames = []
            for index, name in enumerate(('a', 'b')):
                frame = dict(forward_id=name * 32, internal_id='request-A', output_index=index,
                             profile='token_prediction', positions=[index], input_ids=[[8, 1][index]],
                             batch_row=0, logits_indices=[0], rank=0, candidate=1)
                recorder = object.__new__(worker.Recorder)
                recorder.folder = folder
                recorder.pending_vectors = {
                    'raw': (struct.pack('<2f', -index, 3 + index), dict(size=2, dtype='float32')),
                    'processed_probs': (struct.pack('<2f', .25, .75), dict(size=2, dtype='float32'))}
                recorder.commit_prediction_vectors(frame, [1])
                frames.append(frame)
                state.write(folder / ('end-' + frame['forward_id'] + '.json'), {**frame, 'status': 'completed'})
                state.write(folder / f'accepted-{index}.json', {**frame, 'token_id': 1})
            mapped = dict(prompt_ids=[8], internal_id='request-A')
            ready = dict(vocab_size=2, capture_protocol=2)
            for frame in frames:
                def publish():
                    state.write(folder / (frame['forward_id'] + '.json'), frame)
                    state.write(folder / f'prediction-{frame["output_index"]}.json', frame)
                publish()
                prediction(folder, mapped, [1, 1], frame['output_index'], ready)
                original = frame['raw']
                frame['raw'] = frames[1 - frame['output_index']]['raw']
                publish()
                with self.assertRaisesRegex(ValueError, '归属|生产'):
                    prediction(folder, mapped, [1, 1], frame['output_index'], ready)
                frame['raw'] = original
