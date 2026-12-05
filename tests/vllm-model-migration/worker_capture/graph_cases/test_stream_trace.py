"""真实前端 SSE 的延迟迭代、分片原值及引擎增量输出。"""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

VERIFY = next((Path(__file__).resolve().parents[4] / 'skills').rglob('verify-agent/scripts/verify.py'))
sys.path.insert(0,str(VERIFY.parent))
from verification.runtime.capture.adapters import frontend, state
from verification.runtime.capture.adapters.aclgraph import trace_events


class StreamTraceTest(unittest.IsolatedAsyncioTestCase):
    async def test_lazy_delta_trace_returns_original_chunks_with_a_single_bound_id(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, VERIFY_EAGER_ROOT=tmp):
            root = Path(tmp).resolve()
            state.write(root / 'graph.json', {})
            async def generate(request_id, sampling_params):
                for token in (5,7):
                    yield SimpleNamespace(request_id=request_id, finished=token==7,
                        outputs=[SimpleNamespace(token_ids=[token], finish_reason='length' if token==7 else None)])
            client = SimpleNamespace(generate=generate)
            frontend.wrap_client(client)
            chunks = [b'data: {"id":"cm', b'pl-utf","choices":[]}\r\n\r\n',
                      b'data: {"id":"cmpl-utf","choices":[]}\n\n', b'data: [DONE]\n\n']
            @trace_events.frontend
            async def serve():
                async def stream():
                    params=SimpleNamespace(output_kind=SimpleNamespace(name='DELTA'))
                    async for _ in client.generate('cmpl-utf-0',params):
                        pass
                    for part in chunks:
                        yield part
                return stream()
            source = await serve()
            self.assertEqual([chunk async for chunk in source], chunks)
            summary = state.read(trace_events.location(root,'responses','cmpl-utf'))
            self.assertTrue(summary['complete'])
            self.assertEqual(summary['calls'][0]['output_ids'], [5,7])

    async def test_truncated_or_mixed_response_ids_never_certify_a_stream(self):
        from verification.runtime.capture.adapters.aclgraph.stream import traced
        for suffix in ([], [b'data: {"id":"other"}\n\n', b'data: [DONE]\n\n']):
            seen = []
            chunks = [b'data: {"id":"original"}\n\n', *suffix]
            async def source():
                for part in chunks:
                    yield part
            def capture(identity, calls, *, complete):
                seen.append((identity,complete))
            actual = traced(source(), [], trace_events.http_calls, capture)
            self.assertEqual([part async for part in actual], chunks)
            self.assertEqual(seen, [('original',False)])
