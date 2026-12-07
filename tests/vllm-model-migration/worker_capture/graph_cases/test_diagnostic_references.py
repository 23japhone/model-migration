"""CPU golden 输入验证分组因果注意力、GDN 两种状态及原图与重捕图的证据门禁。"""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[4] / 'skills/vllm-model-migration'
sys.path.insert(0,str(ROOT / 'scripts'))
sys.path.insert(0,str(ROOT / 'skills/vllm-migration-execute/skills/verify-agent/scripts'))
sys.path.insert(0,str(ROOT / 'skills/vllm-precision-align/skills/vllm-precision-compare/scripts'))
from comparison.npu_cpu.aclgraph.references import state
from migration_contracts.graph_equivalence import compare


class StateReferences(unittest.TestCase):
    def test_allreduce_compares_device_output_against_same_forward_peer_operands(self):
        import torch
        from comparison.npu_cpu.aclgraph.api import evaluate
        from verification.runtime.capture.diagnostic.seal import locate
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            snap = Snapshots(path)
            entry = {'operator':'vllm.all_reduce.default','execution':{'kind':'graph'},
                     'output':snap.tree(torch.tensor([10.])), 'args':snap.tree((torch.tensor([4.]),'tp:0')),
                     'kwargs':snap.tree({}),'peer_inputs':[snap.tree(torch.tensor([4.])),snap.tree(torch.tensor([6.]))]}
            row = locate({'graph_apis':[entry],'valid_tokens':1},path)
            limits = ({'float32':{'atol':0,'rtol':0}}, {})
            self.assertEqual(evaluate(row,limits)[0]['status'],'pass')
            del row['graph_apis'][0]['peer_inputs']
            self.assertEqual(evaluate(row,limits)[0]['status'],'unsupported_cpu')

    def test_single_selected_rank_gets_other_ranks_actual_collective_operands(self):
        import torch
        from tempfile import TemporaryDirectory
        from verification.evidence import write_json,sha256
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots
        from verification.runtime.capture.diagnostic.collectives import attach
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            frames = []
            rows = [{'module_path':'o','occurrence':0,'rank':0,'graph_apis':[
                {'operator':'vllm.all_reduce.default','group':{'name':'tp:0'},'collective_index':0}]}]
            for rank in (0,1):
                folder=root/str(rank)
                folder.mkdir()
                data=Snapshots(folder).tree(torch.tensor([3.+rank]))
                key={'operator':'vllm.all_reduce.default','module_path':'o','occurrence':0,'collective_index':0}
                proof={'kind':'graph','graph_id':str(rank),'ordinal':1}
                item={**key,'input':data,'execution':proof,'group':{'name':'tp:0','ranks':[0,1],'rank':rank}}
                path=folder/'end-f.json'
                write_json(path,{'forward_id':'f','rank':rank,'replays':[proof],'graph_collectives':[item]})
                frames.append({'path':str(path),'sha256':sha256(path)})
            attach({'original_graph_trace':{},'level':'L1'},rows,frames,'f',2)
            self.assertEqual(len(rows[0]['graph_apis'][0]['peer_inputs']),2)
            with self.assertRaises(ValueError):
                attach({'original_graph_trace':{},'level':'L1'},rows,frames,'other',2)

    def test_token_major_api_compares_only_scheduled_rows_of_padded_graph(self):
        import torch
        from comparison.npu_cpu.aclgraph.api import evaluate
        from verification.runtime.capture.diagnostic.seal import locate
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            snap = Snapshots(path)
            entry = {'operator':'aten.mm.default','execution':{'kind':'graph'},'kwargs':snap.tree({}),
                     'output':snap.tree(torch.tensor([[2.],[111.]])),
                     'args':snap.tree((torch.tensor([[2.],[3.]]),torch.tensor([[1.]])))}
            row = locate({'graph_apis':[entry],'valid_tokens':1},path)
            report, = evaluate(row,({'float32':{'atol':0,'rtol':0}},{}))
            self.assertEqual((report['status'],report['slots'][0]['shape']),('pass',[1,1]))

    def test_maybe_chunk_residual_requires_same_leading_extent_without_runtime_pad_and_rank(self):
        import torch
        from comparison.npu_cpu.aclgraph.replay import api
        from verification.runtime.capture.adapters.aclgraph.diagnostic.operations import ASCEND
        self.assertIn('vllm.maybe_chunk_residual.default',ASCEND)
        x,residual=torch.zeros(3,2),torch.arange(6).reshape(3,2)
        self.assertTrue(torch.equal(api('vllm.maybe_chunk_residual.default',(x,residual),{},3,torch),residual))
        with self.assertRaisesRegex(ValueError,'pad_size'):
            api('vllm.maybe_chunk_residual.default',(x[:1],residual),{},1,torch)

    def test_fused_ascend_rms_uses_dispatcher_schema_defaults_when_arguments_omitted(self):
        import torch
        from comparison.npu_cpu.aclgraph.replay import api
        x=torch.tensor([[3.,4.]])
        residual=torch.ones_like(x)
        w=torch.ones(2)
        out=api('_C_ascend.npu_add_rms_norm_bias.default',(x,residual,w),{},1,torch)
        ref=api('_C_ascend.npu_add_rms_norm_bias.default',(x,residual,w,None,1e-6),{},1,torch)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(out,ref)))

    def test_attention_uses_prefix_and_local_grouped_heads(self):
        import torch
        q,k = torch.zeros(1,2,2),torch.zeros(3,1,2)
        v = torch.tensor([[[1.,1.]],[[2.,2.]],[[6.,6.]]])
        result = state('ascend.attention_backend',(q,k,v,1.),1,torch)
        self.assertTrue(torch.equal(result,torch.full_like(q,3.)))

    def test_padded_capture_metadata_uses_effective_backend_read_length_and_verified_pages(self):
        import torch
        from types import SimpleNamespace
        from verification.runtime.capture.adapters.aclgraph.diagnostic.attention import History
        cache=torch.arange(16).reshape(2,8,1,1)
        owner=SimpleNamespace(snapshot=lambda value:value.clone())
        meta=SimpleNamespace(block_tables=torch.tensor([[1,0]]),seq_lens=torch.tensor([16]))
        saved=History(owner,cache,meta)
        proof={'kv_length':9,'blocks':[1,0],'block_size':8}
        self.assertEqual(saved.valid(9,proof).reshape(-1).tolist(),[8,9,10,11,12,13,14,15,0])
        with self.assertRaises(ValueError):
            saved.valid(9,{**proof,'kv_length':16})

    def test_kv_writes_ignore_padding_but_reject_negative_valid_slot(self):
        import torch
        x = torch.tensor([[[1.]],[[22.]]])
        result = state('ascend.kv_write',(x,x,torch.tensor([4,-1]),7),1,torch)
        self.assertEqual(result[0].flatten().tolist(),[1])
        with self.assertRaisesRegex(ValueError,'槽位'):
            state('ascend.kv_write',(x,x,torch.tensor([-1,4]),7),1,torch)

    def test_conv_state_shift_and_zero_initialization(self):
        import torch
        initial = torch.tensor([[8.],[3.]])
        for flag,first in [(1,13.),(0,2.)]:
            args=(torch.tensor([[2.],[7.]]),torch.ones(3,1),None,initial,torch.tensor([2]),8,torch.tensor([flag]),0)
            out,after=state('ascend.gdn_conv',args,2,torch)
            self.assertEqual(out[0].item(),first)
            self.assertEqual(after.flatten().tolist(),[2.,7.])

    def test_backend_page_table_and_host_conv_route_must_agree(self):
        import torch
        from types import SimpleNamespace
        from verification.runtime.capture.adapters.aclgraph.diagnostic.attention_read import Source
        from verification.runtime.capture.adapters.aclgraph.diagnostic.conv_route import Selection
        key=torch.ones(3,2,1,1)
        value=key.clone()
        history=SimpleNamespace(cache=key,table=torch.tensor([[1,2]]))
        kw=dict(key_cache=key,value_cache=value,context_lens=torch.tensor([3]),scale_value=1.,
                block_table=torch.tensor([[1,2]]))
        owner=SimpleNamespace(read_calls=SimpleNamespace(items=[('self.attn',kw)]))
        origin=Source('self.attn',key,value)
        self.assertEqual(origin.match(owner,3,1,1.,history)['blocks'],[1,2])
        kw['block_table']=torch.tensor([[0,2]])
        with self.assertRaisesRegex(ValueError,'读取块'):
            origin.match(owner,3,1,1.,history)
        choice=Selection.__new__(Selection)
        choice.path,choice.direct='layer.conv',None
        owner.conv_updates={'layer.conv':[{'rows':[4],'offsets':[0,1],'mode':1,'initial':[]}]}
        choice.verify(owner,torch.tensor([4]),1,torch.tensor([True]))
        with self.assertRaisesRegex(ValueError,'host 行'):
            choice.verify(owner,torch.tensor([3]),1,torch.tensor([True]))

    def test_physical_gdn_row_relocation_preserves_all_other_actual_inputs(self):
        import torch
        from tempfile import TemporaryDirectory
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots, input_digest
        from verification.runtime.capture.adapters.aclgraph.diagnostic.state_identity import match_input
        with TemporaryDirectory() as tmp:
            snap=Snapshots(Path(tmp))
            kw=snap.tree({})
            values=[]
            for slot, value in ((2,3.),(8,3.),(2,4.)):
                arg=snap.tree((torch.tensor([value]),None,None,None,None,None,None,None,torch.tensor([slot]),10))
                digest=match_input('ascend.gdn_recurrent',arg,kw)
                values.append((digest,input_digest(arg,kw)))
            self.assertEqual(values[0][0],values[1][0])
            self.assertNotEqual(values[0][1],values[1][1])
            self.assertNotEqual(values[0][0],values[2][0])

    def test_isolated_api_reference_revalidates_observed_gdn_physical_row(self):
        import torch
        from tempfile import TemporaryDirectory
        from verification.runtime.capture.diagnostic.seal import locate
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots, input_digest
        from verification.runtime.capture.adapters.aclgraph.diagnostic.state_identity import binding,match_input
        from comparison.npu_cpu.aclgraph.api import evaluate
        q=torch.ones(1,1,1)
        op='ascend.gdn_recurrent'
        args=(q,q,q,torch.zeros(1,1),torch.ones(1,1),torch.zeros(1,1,1),1.,False,
              torch.tensor([1]),3,torch.tensor([0,1]))
        with TemporaryDirectory() as tmp:
            path=Path(tmp).resolve()
            snap=Snapshots(path)
            a,k=snap.tree(args),snap.tree({})
            api={'operator':op,'args':a,'kwargs':k,'output':snap.output(state(op,args,1,torch)),
                 'execution':{'kind':'outside_graph'}}
            row=locate({'graph_apis':[api],'valid_tokens':1,'reference_hint':{'operator':op},
                        'physical_input_sha256':input_digest(a,k),'input_sha256':match_input(op,a,k),
                        'state_row_binding':binding(op,args)},path)
            limits=({'float32':{'atol':0,'rtol':0}}, {})
            self.assertEqual(evaluate(row,limits)[0]['status'],'pass')
            row['state_row_binding']['physical_row']=2
            self.assertEqual(evaluate(row,limits)[0]['status'],'missing_evidence')

    def test_gdn_state_decay_and_update_independently(self):
        import torch
        q=k=torch.ones(1,1,1)
        args=(q,k,q*6,torch.tensor([[0.]]),torch.tensor([[.5]]),torch.tensor([[[2.]]]),1.,False,
              torch.tensor([1]),3,torch.tensor([0,1]))
        out,after=state('ascend.gdn_recurrent',args,1,torch)
        self.assertEqual((out.item(),after.item()),(4.,4.))
        out,native,written=state('ascend.gdn_chunk',(*args,'bfloat16'),1,torch)
        self.assertEqual((out.item(),native.item(),written.dtype),(4.,4.,torch.bfloat16))


class GraphEquivalence(unittest.TestCase):
    def trace(self,name,mode,segments,members):
        db={}
        ranks=[]
        for rank in range(members):
            events=[]
            for i in range(segments):
                key=f'{name}-{rank}-{i}'
                event={'mode':mode,'descriptor':f'last-{i}','graph_id':key,'wrapper_id':key,
                       'ordinal':3,'capture':key}
                db[key]={**event,'segment_fingerprint':f'fx-{rank}-{i}'}
                events.append(event)
            original=f'{name}-{rank}'
            db[original]={'rank':rank,'replays':events,'step':{'forward_id':name},'replay_errors':[]}
            ranks.append({'rank':rank,'mode':mode,'replays':events,'source':original})
        frame={'forward_id':name,'ranks':ranks,'position':0,'count':4,'phase':'prefill','output_index':0}
        return {'status':'completed','requested_mode':mode,'tp_size':members,'forwards':[frame]},db

    def test_recapture_allows_new_ids_checks_every_rank_and_segment(self):
        for mode,count in [('FULL',1),('PIECEWISE',3)]:
            for tp in (1,2):
                a,x=self.trace('one',mode,count,tp)
                b,y=self.trace('two',mode,count,tp)
                load=(x|y).__getitem__
                proof=compare(a,b,1,False,load)
                self.assertEqual(proof['relation'],'recaptured_matching_replay_structure')
                with self.assertRaises(ValueError):
                    compare(a,b,1,True,load)
                b['forwards'][0]['ranks'].pop()
                with self.assertRaisesRegex(ValueError,'rank'):
                    compare(a,b,1,False,load)
