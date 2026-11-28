"""客户从一轮退化成绩续接独立导出的双 rank GPU 原件。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tensor_stage_fixture as fixture
import test_customer_verdicts as customer
import test_tensor_tp as tp
from mirror_npu_tensor_package import mirror


class CustomerTP(unittest.TestCase):
    def test_portable_tp_evidence_and_partial_receipts(self):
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
        scope = fixture.get(fixture.common_scope(flow.root))
        scope.update(model_identity=flow.protocol['model_identity'], topology=tp.TOPOLOGY,
                     runtime_versions={side:tp.VERSIONS for side in ('gpu','npu')})
        for slot in scope['calls'][0]['slots']:
            slot['tp_layout'] = {side:tp.SHARDS for side in ('gpu','npu')}
        refs.append(fixture.put(flow.root/'scope.json', scope))
        second = flow.invoke(refs, previous=first)
        token = second['token_alignment'][0]['token_report']
        self.assertEqual(fixture.get(token)['cases'][0]['first_anomalous_token'], 2)
        plan = second['tensor_alignment'][0]['plans'][0]
        npu = tp.build_index(flow.root/'npu-ranks', plan, 'npu')
        for mode, result in [('match','aligned'),('rank1-mismatch','mismatch'),
                             ('missing-rank1','insufficient_evidence')]:
            with self.subTest(mode=mode):
                export = flow.root / ('export-' + mode)
                index = mirror(Path(npu['path']), Path(plan['path']), export, mode)
                imported = export.rename(flow.root/('imported-' + mode))
                gpu = fixture.bind(imported / Path(index['path']).name)
                receipt = flow.invoke([gpu, npu], previous=second, tensor_only=True)
                self.assertEqual(receipt['task_quality'][0]['report'], quality)
                self.assertEqual(receipt['token_alignment'][0]['token_report'], token)
                row = receipt['alignment_summary']['operator_tensor']['cases'][0]
                self.assertEqual(row['result'], result, row)
                if result == 'mismatch':
                    self.assertEqual(row['first_exceedance']['ranks'], {'gpu':1, 'npu':1})
