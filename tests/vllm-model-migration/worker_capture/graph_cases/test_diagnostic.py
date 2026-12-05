"""真实 CPU 运算模拟观测缓冲区的设备更新，核对导出来源及缺失边界。"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[4] / 'skills/vllm-model-migration/skills'
sys.path.insert(0, str(ROOT / 'vllm-migration-execute/skills/verify-agent/scripts'))
sys.path.insert(0, str(ROOT / 'vllm-precision-align/skills/vllm-precision-compare/scripts'))
from verification.runtime.capture.adapters.aclgraph.diagnostic import GraphDiagnostic
from verification.runtime.capture.adapters.aclgraph.replay import capturing, active


class DiagnosticTests(unittest.TestCase):
    def test_capture_sizes_cannot_exhaust_each_others_storage_or_outside_graph_reserve(self):
        import torch
        rec = GraphDiagnostic(torch.nn.Sequential(), {'layers':[]}, 0, max_bytes=36, capture_sizes=[1,32])
        for bucket in (32,1):
            binding = {'diagnostic_bucket':bucket}
            token = capturing.set(binding)
            try:
                rec.snapshot(torch.ones(3))
                with self.assertRaisesRegex(ValueError,'预算'):
                    rec.snapshot(torch.ones(1))
            finally:
                capturing.reset(token)
        with TemporaryDirectory() as tmp:
            rec.start(Path(tmp), {'forward_id':'f','count':1}, {'level':'L0','targets':[]})
            token = active.set(rec)
            try:
                rec.snapshot(torch.ones(3))
                rec.finish()
            finally:
                active.reset(token)
        self.assertEqual(rec.bytes,24)

    def test_higher_order_fusion_runs_with_its_own_dispatch(self):
        import torch
        from torch._higher_order_ops.cond import cond_op
        rec = GraphDiagnostic(torch.nn.Sequential(), {'layers':[]}, 0)
        with rec.dispatch():
            value = cond_op(torch.tensor(True),lambda x:x+3,lambda x:x-2,(torch.tensor(4),))
        self.assertEqual(value.item(),7)

    def test_capture_once_export_current_replay_and_rank(self):
        import torch
        model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
        rec = GraphDiagnostic(model, {'layers': []}, 1)
        binding = {'buffers': {}}
        token = capturing.set(binding)
        try:
            with rec.dispatch():
                model(torch.tensor([[1., 2.]]))
        finally:
            capturing.reset(token)
        with TemporaryDirectory() as root:
            frame = {'forward_id':'request-forward','count':1,'graph_mode':'FULL','errors':[]}
            rec.start(Path(root), frame, {'level':'L0','targets':[]})
            rec.replayed({'binding':binding, 'graph_id':'full', 'ordinal':3})
            rec.finish()
            row, = frame['tensors']
            self.assertEqual(row['rank'], 1)
            self.assertEqual(row['execution']['graph_id'], 'full')
            self.assertEqual(row['execution']['ordinal'], 3)
            self.assertEqual(row['args']['items'][0]['shape'], [1, 2])
            self.assertEqual(frame['tensor_errors'], [])
            api_dir = Path(root) / 'l1'
            api_dir.mkdir()
            rec.start(api_dir, frame, {'level':'L1','targets':[{
                key:row[key] for key in ('rank','module_path','occurrence','input_sha256')}]})
            rec.replayed({'binding':binding, 'graph_id':'full', 'ordinal':4})
            rec.finish()
            self.assertTrue(any(api['operator'] == 'aten.mm.default' for api in frame['tensors'][0]['graph_apis']))

    def test_missing_input_marker_identifies_the_unobservable_boundary(self):
        from collections import Counter
        from verification.runtime.capture.adapters.aclgraph.diagnostic.export import process
        with self.assertRaisesRegex(ValueError,'模块输入观察点缺失'):
            process(None,None,Counter(),{},{},{'path':'layer.proj','side':'output'},0)

    def test_native_aten_replay_uses_exact_captured_dispatcher_overload(self):
        from comparison.npu_cpu.api.runtime import aten_bindings
        row={'graph_apis':[{'operator':'aten.add.Tensor','isolated_name':'Aten.add.1.forward'}]}
        self.assertEqual(aten_bindings(row,['Aten.add.1.forward']),{'add':'add.Tensor'})
        row['graph_apis'][0]['isolated_name']='Aten.mm.1.forward'
        with self.assertRaises(ValueError):aten_bindings(row,['Aten.mm.1.forward'])

    def test_original_graph_output_failure_remains_when_isolated_replay_passes(self):
        import torch
        from unittest.mock import patch
        from comparison.npu_cpu import api
        from verification.runtime.capture.diagnostic.seal import locate
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            snap=Snapshots(folder)
            x=torch.ones(1,2)
            observed={'operator':'aten.mm.default','execution':{'kind':'graph','graph_id':'a','ordinal':2},
                      'args':snap.tree((x,x.T)),'kwargs':snap.tree({}),'output':snap.output(torch.zeros(1,1))}
            row=locate({'graph_apis':[observed],'valid_tokens':1,'api_names':['Aten.mm.0.forward']},folder)
            with patch.object(api,'replay',return_value=([{'status':'pass'}],{'summary':'fixture'})):
                actual,isolated=api.compare_observed(row,{'graph_trace':{}},None,folder,({'float32':{'atol':0,'rtol':0}},{}))
            self.assertEqual(actual[0]['status'],'numeric_error')
            self.assertEqual(isolated['apis'][0]['status'],'pass')
            self.assertEqual(actual[0]['execution']['graph_id'],'a')

    def test_graph_tp_rows_sum_actual_rank_contributions(self):
        import torch
        from comparison.npu_cpu.l0 import compare
        from verification.runtime.capture.diagnostic.seal import locate
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots,input_digest
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            snap=Snapshots(folder)
            rows=[]
            for rank,x in enumerate((2.,5.)):
                args=snap.tree((torch.tensor([[x]]),))
                kwargs=snap.tree({})
                row={'module_path':'row','rank':rank,'occurrence':0,'ordinal':0,'forward_id':'sample',
                     'module_type':'vllm_ascend.ops.linear.AscendRowParallelLinear','args':args,'kwargs':kwargs,
                     'input_sha256':input_digest(args,kwargs),'output':snap.tree(torch.tensor([[7.]])),
                     'parameters':{'weight':snap.parameter(torch.ones(1,1))},'buffers':{},
                     'reference_hint':{'kind':'graph.linear','row_parallel':True,'tp_size':2,'tp_rank':rank,
                         'return_bias':False,'skip_bias_add':False,'input_is_parallel':True,
                         'gather_output':False,'reduce_results':True}}
                rows.append(locate(row,folder))
            capture={'modules':rows,'uncovered':[],'forward_id':'sample'}
            policy=({'float32':{'atol':0,'rtol':0}}, {})
            modules,failed,gaps=compare(capture,2,policy,torch)
            self.assertEqual([m['result'] for m in modules],['pass','pass'])
            self.assertFalse(failed or gaps)
            capture['modules']=rows[1:]
            modules,_,gaps=compare(capture,2,policy,torch)
            self.assertEqual(modules[0]['result'],'not_evaluated')
            self.assertTrue(gaps)

    def test_segmented_graph_keeps_actual_outside_execution(self):
        import torch
        model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.LayerNorm(2))
        rec=GraphDiagnostic(model,{'layers':[]},0)
        x=torch.zeros(1,2)
        binding={}
        token=capturing.set(binding)
        try:
            with rec.dispatch():
                intermediate=model[0](x)
        finally:
            capturing.reset(token)
        with TemporaryDirectory() as root:
            frame={'forward_id':'f','count':1,'graph_mode':'PIECEWISE','errors':[]}
            rec.start(Path(root),frame,{'level':'L0','targets':[]})
            rec.replayed({'binding':binding,'graph_id':'segment-0','ordinal':1})
            token=active.set(rec)
            try:
                with rec.dispatch():
                    model[1](intermediate)
            finally:
                active.reset(token)
            rec.finish()
            self.assertEqual([(r['module_path'],r['execution']['kind']) for r in frame['tensors']],
                             [('0','graph'),('1','outside_graph')])

    def test_missing_or_fused_boundary_stays_uncovered(self):
        import torch
        rec = GraphDiagnostic(torch.nn.Sequential(torch.nn.Linear(2,2)), {'layers':[]}, 0)
        with TemporaryDirectory() as root:
            frame = {'count':1,'forward_id':'f','errors':[]}
            rec.start(Path(root), frame, {'level':'L0','targets':[]})
            rec.finish()
            self.assertFalse(frame['tensors'])
            self.assertIn('0', [gap['module_path'] for gap in frame['tensor_errors']])
