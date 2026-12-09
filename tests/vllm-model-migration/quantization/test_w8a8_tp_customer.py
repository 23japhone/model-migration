"""W8A8 TP diagnosis resumes from the three-layer customer workflow."""
from pathlib import Path
import unittest

from .test_w8a8_customer import declaration, gpu_bundle, get, predictions_for_phase, put, runtime
from .test_w8a8_tp import cpu, material, row_members


NPU_TP = {'tp_size':2, 'devices':['0','1']}


def npu_tp2(source):
    bundle = get(source)
    item, = bundle['cases']
    record = {**get(item['record']), 'topology':NPU_TP}
    item['record'] = put(Path(item['record']['path']), record)
    review = {**get(item['review']), 'record_sha256':item['record']['sha256']}
    item['review'] = put(Path(item['review']['path']), review)
    return put(Path(source['path']), bundle)


@unittest.skipUnless(cpu.torch, '需要 CPU PyTorch')
class W8A8TPResidents(unittest.TestCase):
    def check_collective(self, mode, phase, devices):
        flow = runtime.flow(self, declaration(mode))
        first = flow.invoke([])
        npu, gpu = predictions_for_phase(flow.root, first['task_quality'][0]['report'], phase)
        gpu = gpu_bundle(gpu, mode, flow.protocol['model_identity'], devices)
        rows = row_members(material(self), mode, bad_collective=True)
        capture = put(flow.root/'tp2-w8a8.json', {'modules':rows, 'l1_modules':rows,
                                                 'uncovered':[], 'topology':NPU_TP})
        with runtime.enabled(flow, capture):
            third = flow.invoke([npu_tp2(npu), gpu], previous=first, tensor_only=True)
        case, = third['alignment_summary']['operator_tensor']['cases']
        self.assertEqual(case['result'], 'mismatch', case)
        l1, = case['l1']
        self.assertEqual([target['rank'] for target in l1['targets']], [0,1])
        self.assertIn('api_report', l1, l1)
        report = get(l1['api_report'])
        self.assertEqual([row['observed_execution']['device'] for row in report['modules']], ['cpu','cpu'])
        fault, = report['failed_apis']
        self.assertEqual((fault['kind'],fault['boundary']), ('distributed_api','collective'))
        self.assertEqual([slot['rank'] for slot in fault['slots']], [0,1])

    def test_gpu_tp1_npu_tp2_prefill_and_decode(self):
        for mode in ('static','dynamic'):
            for phase in ('prefill','decode'):
                with self.subTest(mode=mode, phase=phase):
                    self.check_collective(mode, phase, ('4',))

    def test_gpu_tp2_npu_tp2(self):
        self.check_collective('static', 'decode', ('4','5'))

    def test_only_failed_rank_is_replayed_for_a_local_gemm(self):
        flow = runtime.flow(self, declaration('dynamic'))
        first = flow.invoke([])
        npu, gpu = predictions_for_phase(flow.root, first['task_quality'][0]['report'], 'decode')
        gpu = gpu_bundle(gpu, 'dynamic', flow.protocol['model_identity'])
        rows = row_members(material(self), 'dynamic', bad_gemm=True)
        capture = put(flow.root/'one-failed-rank.json', {'modules':rows,'l1_modules':rows,
                                                        'uncovered':[],'topology':NPU_TP})
        with runtime.enabled(flow, capture):
            third = flow.invoke([npu_tp2(npu), gpu], previous=first, tensor_only=True)
        case, = third['alignment_summary']['operator_tensor']['cases']
        l1, = case['l1']
        self.assertEqual(l1['target']['rank'], 1)
        report = get(l1['api_report'])
        result, = report['failed_apis']
        self.assertEqual((result['rank'],result['boundary']), (1,'gemm'))
