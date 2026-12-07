import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .fixture import Sample, put
from verification.runtime.capture import quantized
from verification.runtime.capture.adapters.quantization import worker
from migration_contracts import graph_mode
from migration_contracts.quantized_receipt import validate_replays
from verification.runtime.capture.adapters.quantization import capture, scope
import sys


class QuantizationEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def proof(self, s):
        return quantized.case_proof(s.root, s.case, s.workers, s.mode, s.graph)

    def test_six_deployments(self):
        for mode in ('eager', 'FULL', 'PIECEWISE'):
            for size in (1, 2):
                with self.subTest(mode=mode, size=size):
                    s = Sample(self.root / f'{mode}{size}', size, mode)
                    self.assertEqual(len(self.proof(s)['ranks']), size)

    def test_missing_rank_and_wrong_request(self):
        s = Sample(self.root, 2, 'eager')
        s.frame_file(1).unlink()
        with self.assertRaises(FileNotFoundError):
            self.proof(s)
        put(s.frame_file(1), {'rank':1, 'pid':101,'step':{**s.step,'internal_id':'other'},'calls':['linear']})
        with self.assertRaisesRegex(ValueError, '前向'):
            self.proof(s)

    def test_graph_reuse_rechecks_original_captured_graph(self):
        s = Sample(self.root, 2, 'PIECEWISE')
        row = self.proof(s)
        s.graph['requests'][0]['case_id'] = s.case['id']
        validate_replays(row, s.graph, s.mode)
        capture_id = row['ranks'][1]['graph_ids'][0]
        put(s.root / ('graph-' + capture_id + '.json'), {})
        with self.assertRaisesRegex(ValueError, '摘要'):
            validate_replays(row, s.graph, s.mode)

    def test_warmup_and_unrelated_graph_are_insufficient(self):
        s = Sample(self.root, 1, 'FULL')
        trace = json.loads((self.root/'trace.json').read_text())
        events = trace['forwards'][0]['ranks'][0]['replays']
        path = Path(events[0]['capture']['path'])
        events[0]['capture'] = put(path, {'graph_id':events[0]['graph_id'],'quant_rank':0,'quantized_calls':[]})
        s.graph['requests'][0]['trace'] = put(self.root/'trace.json',trace)
        put(s.frame_file(0), {'rank':0,'pid':100,'step':s.step,'calls':['linear']})
        with self.assertRaisesRegex(ValueError,'实际量化调用'):
            self.proof(s)
        trace['response_id'] = 'another'
        s.graph['requests'][0]['trace'] = put(self.root/'trace.json',trace)
        with self.assertRaisesRegex(ValueError,'图重放'):
            self.proof(s)

    def test_floating_fallback_and_unknown_are_distinct(self):
        s = Sample(self.root, 1, 'eager')
        inv = s.workers[0]['inventory']
        inv['layers']['linear']['status'] = 'float'
        with self.assertRaises(quantized.Mismatch):
            quantized.check_inventory(s.workers[0], s.info, 'float16')
        inv['resolved'] = None
        with self.assertRaisesRegex(ValueError,'缺少'):
            quantized.check_inventory(s.workers[0], s.info, 'float16')

    def test_native_capture_uses_exact_graph_excluding_warmup(self):
        class Graph:
            def capture_begin(self):
                pass
            def capture_end(self):
                pass
        layer = object()
        method = SimpleNamespace(apply=lambda layer: 42)
        worker.observe_method(method, {id(layer):'linear'})
        capture.install(Graph)
        binding = {}
        token = worker.capturing.set(binding)
        graph = Graph()
        try:
            method.apply(layer)
            self.assertNotIn('quant_graph_calls', binding)
            graph.capture_begin()
            self.assertEqual(method.apply(layer), 42)
            graph.capture_end()
            self.assertNotIn('active_quant_graph', binding)
            self.assertEqual(binding['quant_graph_calls'], {graph:{'linear'}})
        finally:
            worker.capturing.reset(token)

    def test_modelslim_uses_registered_scheme_for_each_format(self):
        class W4:
            pass
        class W8:
            pass
        registry = SimpleNamespace(get_scheme_class=lambda fmt, kind:{'W4A8':W4,'W8A8':W8}.get(fmt) if kind == 'linear' else None)
        with patch.dict(sys.modules, {'vllm_ascend.quantization.methods':registry}):
            self.assertEqual(scope.scheme_status(W4(), {'W4A8'}), 'quantized')
            self.assertEqual(scope.scheme_status(W8(), {'W4A8'}), 'mismatch')
            self.assertEqual(scope.scheme_status(W4(), {'future'}), 'unobserved')

    def test_compute_dtype_for_quantized_graph_only(self):
        recipe = {'max_num_seqs':1,'dtype':'float16'}
        for mode in graph_mode.MODES:
            self.assertEqual(graph_mode.options(mode,recipe,{},1,True)['compilation_config']['cudagraph_mode'],mode)
            with self.assertRaises(ValueError):
                graph_mode.options(mode,recipe,{},1)
            with self.assertRaises(ValueError):
                graph_mode.options(mode,{**recipe,'dtype':'float8'}, {},1,True)

    def test_observed_method_preserves_original_result_and_call_scope(self):
        class Method:
            def apply(self, layer, value):
                return value + 3
        layer = object()
        method = Method()
        worker.observe_method(method, {id(layer):'layer'})
        self.assertEqual(method.apply(layer, 1), 4)
        seen = set()
        token = worker.calls.set(seen)
        try:
            self.assertEqual(method.apply(layer, 4), 7)
            self.assertEqual(seen, {'layer'})
        finally:
            worker.calls.reset(token)
