"""客户从一轮退化成绩续接独立导出的双 rank GPU 原件。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tensor_stage_fixture as fixture
import test_customer_verdicts as customer
import test_tensor_tp as tp


class CustomerTP(unittest.TestCase):
    def test_npu_tp_replay_keeps_device_order_without_gpu_tensor_topology(self):
        flow = customer.CustomerVerdicts()
        flow.setUp()
        self.addCleanup(flow.doCleanups)
        flow.raw['environment']['available_npu_devices'] = [1, 2]
        measured = fixture.get(flow.projection)
        flow.projection = fixture.put(Path(flow.projection['path']), {**measured, 'topology':tp.TOPOLOGY['npu']})
        first = flow.invoke([])
        quality = first['task_quality'][0]['report']
        self.assertEqual(first['task_quality_conclusion']['precision_target'], 'fail')
        refs = [fixture.token_bundle(flow.root, quality, side) for side in ('gpu','npu')]
        second = flow.invoke(refs, previous=first, tensor_only=True)
        token = second['token_alignment'][0]['token_report']
        self.assertEqual(fixture.get(token)['cases'][0]['first_anomalous_token'], 2)
        row = second['tensor_alignment'][0]
        plan = fixture.get(row['diagnostic_requests'][0])
        self.assertEqual(plan['npu_replay']['topology'], tp.TOPOLOGY['npu'])
        self.assertEqual(plan['hardware'], ['npu', 'cpu'])
        self.assertEqual(row['alignment_status'], 'awaiting_collection')
