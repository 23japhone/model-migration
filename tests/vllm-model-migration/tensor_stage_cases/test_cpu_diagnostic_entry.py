"""客户签发的单题诊断可直接进入 tensor，来源或前文被改动时拒绝采集。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tensor_stage_fixture import STAGE, get, put, quality_fixture, stage, token_bundle


class DiagnosticEntry(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        quality = quality_fixture(self.root)
        bundles = [token_bundle(self.root, quality, side) for side in ('gpu', 'npu')]
        token = stage(self.root, 'token', 'predictions', {'schema_version': '1.0', 'quality_report': quality,
                      'bundles': bundles, 'token_alignment': {'raw_logits': {'atol': 0}, 'processed_scores': {'atol': 0}}})
        issued = stage(self.root, 'tensor', 'alignment', {'schema_version': '1.0', 'quality_report': quality,
                       'token_report': token['token_report'], 'handoff': 'npu_cpu', 'evidence': []})
        self.diagnostic, = issued['diagnostic_requests']

    def invoke(self, source, *args):
        return subprocess.run([sys.executable, '-B', str(STAGE), '--action', 'tensor', '--request', source['path'],
            '--work-root', str(self.root/'retry'), '--run-id', 'direct', *args], capture_output=True, text=True)

    def test_direct_retry_preserves_original_reference_without_runtime(self):
        planned = self.invoke(self.diagnostic, '--plan')
        self.assertEqual(planned.returncode, 0, planned.stderr)
        self.assertFalse((self.root/'retry').exists())
        result = self.invoke(self.diagnostic)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = get(json.loads(result.stdout)['tensor_report'])
        case, = report['cases']
        self.assertEqual(case['result'], 'awaiting_collection')
        self.assertEqual(case['diagnostic_request'], self.diagnostic)
        self.assertTrue(case['reason'])

    def test_modified_prefix_rejected_before_collection(self):
        tampered = put(self.root/'forged.json', {**get(self.diagnostic), 'prefix_token_ids': [65123]})
        result = self.invoke(tampered)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(list((self.root/'retry').rglob('*capture*')))
