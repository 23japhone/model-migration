"""组件验收的输入必须来自同一部署的真实 NPU Token 回执。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4] / 'skills/vllm-model-migration/skills'
sys.path.insert(0, str(ROOT / 'vllm-migration-execute/skills/verify-agent/scripts'))
from verification.runtime.capture.diagnostic import component


class ComponentTests(unittest.TestCase):
    def test_uses_actual_target_prefix_and_rejects_foreign_deployment(self):
        sample = dict(evidence_kind='runtime', sample_id='s', prompt_token_ids=[10], output_token_ids=[20,30], graph_trace='graph')
        receipt = dict(profile='token_prediction',source='deployment',sample_key='s',token_sample='sample',graph_trace='graph')
        with patch.object(component,'read_bound',side_effect={'receipt':receipt,'sample':sample}.__getitem__):
            context = component.context('receipt','deployment',2)
            self.assertEqual(context['prefix_token_ids'], [10,20])
            with self.assertRaises(ValueError):
                component.context('receipt','foreign',2)

    def test_first_difference_must_bind_measured_npu_sample_and_actual_position(self):
        report = dict(operation='token',result='mismatch',validity='valid',task_id='vllm-precision-compare',
                      first_anomalous_token=2,evidence={'request':'inputs','npu':'n','gpu':'g'},
                      evidence_kind={'npu':'runtime','gpu':'runtime'},sample_id='s')
        inputs = {'npu':'n','gpu':'g','case':{'sample_id':'s'}}
        with patch.object(component,'read_bound',side_effect={'report':report,'inputs':inputs}.__getitem__):
            component.check_trigger('report',{'token_sample':'n','sample_key':'s'},2)
            with self.assertRaises(ValueError):
                component.check_trigger('report',{'token_sample':'n','sample_key':'s'},1)

    def test_component_capture_cannot_pass_as_customer_capture(self):
        plan = {'component_probe':{'original_receipt':'actual'}}
        self.assertEqual(component.identity(plan), {'format':'npu-graph-component-capture-v1',**plan})
        self.assertEqual(component.identity({'diagnostic_request':'customer'}), {
                         'format':'npu-cpu-worker-capture-v1','diagnostic_request':'customer'})
