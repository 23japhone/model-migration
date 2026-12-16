"""混批物理前向、延迟返回以及 CPU 非零成员行归属。"""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'skills/vllm-migration-execute/skills/verify-agent/scripts'))
sys.path.insert(0, str(ROOT/'skills/vllm-precision-align/skills/verify-agent-plus/scripts'))
sys.path.insert(0, str(ROOT/'skills/vllm-precision-align/skills/vllm-precision-compare/scripts'))

from verification.runtime.capture.adapters import state
from verification.runtime.capture.adapters.aclgraph.trace_events import location, map_request, publish_http
from verification.runtime.capture.adapters.batch import workload_trace as observer
from verification.runtime.capture.batch_identity.workload_receipt import trace


class WorkerTrace(unittest.TestCase):
    def capture(self, root, size):
        import torch
        keys = ['a', 'b']
        prompt = {'a': [1, 2], 'b': [3]}
        requests = {}
        for key in keys:
            req = SimpleNamespace(request_id=key, external_req_id='ext-'+key, prompt_token_ids=prompt[key], num_prompt_tokens=len(prompt[key]))
            requests[key] = req
            map_request(req)
        output = SimpleNamespace(num_scheduled_tokens={'a':2,'b':1}, scheduled_new_reqs=[SimpleNamespace(req_id=k,num_computed_tokens=0) for k in keys],
                                 scheduled_cached_reqs=SimpleNamespace(req_ids=[],num_computed_tokens=[]))
        observer.bind_steps(output, SimpleNamespace(requests=requests))
        runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=keys), logits_indices=torch.tensor([1,2]),
                                 query_start_loc=SimpleNamespace(np=torch.tensor([0,2,3])))
        for rank in range(size):
            frame = output._verify_workload_steps['b'].copy()
            observer.capture_rows(SimpleNamespace(runner=runner,frame=frame,rank=rank),output._verify_workload_steps,
                                  torch.tensor([1,2,3]),torch.tensor([0,1,0]))
        frame.update(observer.member_metadata(frame))
        self.assertEqual((frame['batch_row'], frame['token_range'], frame['packed_logits_index']), (1, [2,3], 2))
        self.assertEqual(observer.sampler_row(frame,torch.tensor([[10],[23]])).tolist(), [[23]])
        fid = frame['forward_id']
        folder = location(root,'requests','b')
        state.publish(folder/'accepted-0.json',{'forward_id':fid,'token_id':23})
        publish_http('resp-b', [{'external_id':'ext-b','output_ids':[23]}], complete=True)
        workers = [{'pid':os.getpid(),'rank':i} for i in range(size)]
        return fid, folder, workers

    def test_all_ranks_shared_and_async_pending(self):
        for size in (1,2,4,8):
            with self.subTest(size=size), TemporaryDirectory() as tmp, patch.dict(os.environ,VERIFY_EAGER_ROOT=tmp):
                root = Path(tmp).resolve()
                policy = {'max_in_flight':2, 'scheduling_mode':'async'}
                state.write(root/'continuous-batch.json',policy)
                fid, folder, workers = self.capture(root,size)
                ready = {'continuous_batching':policy,'rank_workers':workers}
                before = trace(root,'resp-b',ready)
                self.assertEqual((before['shared'],before['overlap'],before['errors']),(True,False,[]))
                pending = Future()
                other = SimpleNamespace(_verify_workload_steps={'a':{'forward_id':'older'}})
                observer.submit([(pending,other,None)],{'b':{'forward_id':fid}},lambda: None,(),{})
                self.assertTrue(trace(root,'resp-b',ready)['overlap'])
                (folder/f'layout-{size-1}-{fid}.json').unlink()
                partial = trace(root,'resp-b',ready)
                self.assertFalse(partial['shared'])
                self.assertEqual(partial['errors'][0]['rank'],size-1)

    def test_delayed_outputs_keep_their_sampling_state(self):
        from verification.runtime.capture.adapters.batch import deferred
        finished = []
        class Recorder:
            def finish(self, result):
                finished.append((self.frame['key'],self.folder,self.pending_vectors['raw'],result))
        rec = Recorder()
        wrappers = []
        states = []
        for key in ('left','right'):
            rec.pending = object()
            states.append(rec.pending)
            rec.folder = key
            rec.frame = {'key':key,'batch_layout':[1,2]}
            rec.pending_vectors = {'raw':key+'-raw'}
            deferred.bind(rec)
        for key, pending in zip(('left','right'),states):
            deferred.select(rec,pending)
            wrapper = SimpleNamespace(get_output=lambda k=key:k.upper())
            deferred.finish(rec,wrapper)
            wrappers.append(wrapper)
        self.assertEqual([w.get_output() for w in reversed(wrappers)], ['RIGHT','LEFT'])
        self.assertEqual(finished, [('right','right','right-raw','RIGHT'),('left','left','left-raw','LEFT')])

    def test_graph_api_only_compares_second_member(self):
        import torch
        from comparison.npu_cpu.aclgraph.api import evaluate
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots
        from verification.runtime.capture.diagnostic.seal import locate
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            snap = Snapshots(path)
            x = torch.tensor([[1.], [2.], [3.], [4.]])
            entry = {'operator':'aten.mm.default','execution':{'kind':'graph'},'args':snap.tree((x,torch.ones((1,1)))),
                     'kwargs':snap.tree({}), 'output':snap.tree(torch.tensor([[99.],[99.],[3.],[99.]]))}
            row = locate({'graph_apis':[entry],'valid_tokens':1,'token_range':[2,3]},path)
            report, = evaluate(row,({'float32':{'atol':0,'rtol':0}},{}))
            self.assertEqual(report['status'],'pass')

    def test_graph_quantization_slices_only_per_token_operands(self):
        import torch
        from verification.runtime.capture.adapters.aclgraph.diagnostic.quantization.export import quantize
        x = torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
        scales = torch.tensor([0.1,0.2,0.3])
        entry = {'operator':'dynamic','execution':{},'inputs':{'input':x,'weight_scale':torch.tensor([4.,9.])},
                 'outputs':{'output':x.to(torch.int8),'token_scale':scales}}
        row = quantize(entry,SimpleNamespace(tree=lambda v:v),slice(1,2))
        self.assertEqual(row['input'].tolist(), [[3.,4.]])
        self.assertTrue(torch.equal(row['token_scale'],scales[1:2]))
        self.assertEqual(row['weight_scale'].tolist(), [4.,9.])

    def test_gdn_conv_uses_current_member_state_and_input(self):
        import torch
        from verification.runtime.capture.adapters.aclgraph.diagnostic.member import state_inputs
        args = (torch.tensor([[9.],[1.],[2.]]),None,None,torch.tensor([[12.],[23.]]),torch.tensor([5,8]),10,torch.tensor([0,1]),1,None)
        row = {'raw_args':args,'apis':[{}],'state_operator':'ascend.gdn_conv','member_row':1}
        state_inputs(None,row,slice(1,3))
        projected = row['raw_args']
        self.assertEqual([projected[i].tolist() for i in (0,3,4,6)], [[[1.],[2.]],[23.],[8],[1]])
