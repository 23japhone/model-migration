"""读取证据必须来自实际调用的注意力算子。"""
from contextlib import ExitStack, nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

VERIFY = next((Path(__file__).resolve().parents[4] / 'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))
from verification.runtime.capture.adapters.decode_cache import hooks

torch_npu = SimpleNamespace(npu_fused_infer_attention_score=lambda **kwargs: kwargs['key'])


class DeviceOperator:
    @staticmethod
    def reshape_and_cache(**kwargs):
        return kwargs

    @classmethod
    def npu_fused_infer_attention_score(cls, *, key, bypass=False):
        if bypass:
            return key
        return torch_npu.npu_fused_infer_attention_score(key=key + 1)


class Impl:
    def reshape_and_cache(self, **kwargs):
        return DeviceOperator.reshape_and_cache(**kwargs)

    def forward_fused_infer_attention(self, **kwargs):
        return delegated_read(**kwargs)


def delegated_read(**kwargs):
    return DeviceOperator.npu_fused_infer_attention_score(**kwargs)


class AttentionRead(unittest.TestCase):
    def test_observes_actual_device_call_and_preserves_alternative_path(self):
        impl, other = Impl(), Impl()
        calls, ops, errors = [], [], []
        capture = SimpleNamespace(before_write=calls.append, after_write=lambda: None, read=calls.append)
        with ExitStack() as stack:
            stack.enter_context(patch.object(hooks, 'observer_only', nullcontext))
            hooks.bind_attention(stack, impl, capture, ops, errors)
            self.assertEqual(impl.forward_fused_infer_attention(key=5), 6)
            self.assertEqual(impl.forward_fused_infer_attention(key=5, bypass=True), 5)
            self.assertEqual(other.forward_fused_infer_attention(key=10), 11)
        self.assertEqual(impl.forward_fused_infer_attention(key=20), 21)
        self.assertEqual((calls, ops, errors), ([{'key': 6}], ['fia'], []))


    def test_missing_native_entry_does_not_block_backend_fallback(self):
        impl = Impl()
        calls, ops, errors = [], [], []
        capture = SimpleNamespace(before_write=calls.append, after_write=lambda: None, read=calls.append)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(vars(torch_npu), clear=True))
            hooks.bind_attention(stack, impl, capture, ops, errors)
            self.assertEqual(impl.forward_fused_infer_attention(key=5, bypass=True), 5)
        self.assertEqual((calls, ops), ([], []))
        self.assertEqual(len(errors), 1)

    def test_overlapping_threads_keep_their_native_observer_and_restore_on_failure(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from verification.runtime.capture.adapters.decode_cache.native import intercept

        original = torch_npu.npu_fused_infer_attention_score
        barrier = Barrier(3, timeout=5)
        def worker(tag):
            seen = []
            def observe(op):
                def call(**kwargs):
                    seen.append(kwargs['key'])
                    return op(**kwargs)
                return call
            with self.assertRaisesRegex(ValueError, 'done'):
                with intercept(torch_npu, 'npu_fused_infer_attention_score', observe):
                    barrier.wait()
                    self.assertEqual(torch_npu.npu_fused_infer_attention_score(key=tag), tag)
                    barrier.wait()
                    raise ValueError('done')
            return seen
        with ThreadPoolExecutor(2) as pool:
            left, right = (pool.submit(worker, tag) for tag in (1, 2))
            barrier.wait()
            self.assertEqual(torch_npu.npu_fused_infer_attention_score(key=9), 9)
            barrier.wait()
            self.assertEqual((left.result(), right.result()), ([1], [2]))
        self.assertIs(torch_npu.npu_fused_infer_attention_score, original)
