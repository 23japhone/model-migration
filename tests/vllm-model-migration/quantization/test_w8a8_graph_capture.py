"""Exercise graph observation, operator provenance and CPU references with dispatcher fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from .test_w8a8_customer import cpu


@skipUnless(cpu.torch, '需要 CPU PyTorch')
class GraphCapture(TestCase):
    def setUp(self):
        from verification.runtime.capture.adapters.aclgraph.diagnostic import GraphDiagnostic
        from verification.runtime.capture.adapters.aclgraph.replay import capturing
        self.recorder, self.capturing = GraphDiagnostic, capturing
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.install_operators()

    def library(self, namespace):
        library = cpu.torch.library.Library(namespace, 'FRAGMENT')
        self.addCleanup(library._destroy)
        return library

    def install_operators(self):
        torch = cpu.torch
        vllm, npu = self.library('vllm'), self.library('npu')
        vllm.define('quantize(Tensor x, Tensor scale, Tensor inverse, Tensor zero) -> Tensor')
        vllm.impl('quantize',lambda x,scale,inverse,zero:(x.float()*inverse.float()).round().clamp(-128,127).to(torch.int8),'CPU')
        npu.define('npu_dynamic_quant(Tensor x, *, ScalarType? dst_type=None) -> (Tensor, Tensor)')
        npu.impl('npu_dynamic_quant',self.dynamic_quant,'CPU')
        npu.define('npu_quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, Tensor? pertoken_scale=None, '
                   'Tensor? bias=None, ScalarType? output_dtype=None) -> Tensor')
        npu.impl('npu_quant_matmul',self.gemm,'CPU')
        npu.define('npu_add_rms_norm_quant(Tensor x1, Tensor x2, Tensor gamma, Tensor scales1, Tensor zero_points1, '
                   'Tensor? beta=None, *, float epsilon=1e-6) -> (Tensor, Tensor?, Tensor)')
        npu.impl('npu_add_rms_norm_quant',self.fused_static,'CPU')
        npu.define('npu_add_rms_norm_dynamic_quant(Tensor x1, Tensor x2, Tensor gamma, *, float epsilon=1e-6, '
                   'bool[] output_mask=[]) -> (Tensor, Tensor?, Tensor, Tensor, Tensor?)')
        npu.impl('npu_add_rms_norm_dynamic_quant',self.fused_dynamic,'CPU')

    @staticmethod
    def dynamic_quant(x, dst_type=None):
        torch = cpu.torch
        scale = x.float().abs().amax(-1)/127
        divisor = torch.where(scale>0,scale,1)
        return (x.float()/divisor[:,None]).round().clamp(-127,127).to(torch.int8),scale

    @staticmethod
    def gemm(x1, x2, scale, pertoken_scale=None, bias=None, output_dtype=None):
        value = (x1.float() @ x2.float()) * scale.float()
        if pertoken_scale is not None:
            value *= pertoken_scale.float()[:,None]
        if bias is not None:
            value += bias
        return value.bfloat16()

    @staticmethod
    def normalized(x1,x2,gamma,epsilon):
        torch = cpu.torch
        full = x1.float()+x2.float()
        return (full*torch.rsqrt(full.square().mean(-1,keepdim=True)+epsilon)*gamma.float()).bfloat16(),full.bfloat16()

    def fused_static(self,x1,x2,gamma,scales1,zero_points1,beta=None,epsilon=1e-6):
        torch = cpu.torch
        y,full = self.normalized(x1,x2,gamma,epsilon)
        return (y.float()/scales1.float()).round().clamp(-128,127).to(torch.int8),None,full

    def fused_dynamic(self,x1,x2,gamma,epsilon=1e-6,output_mask=()):
        y,full = self.normalized(x1,x2,gamma,epsilon)
        q,scale = self.dynamic_quant(y)
        return q,None,full,scale,None

    def model(self, mode):
        torch = cpu.torch
        cls = type('AscendReplicatedLinear',(torch.nn.Identity,),{'__module__':'vllm_ascend.ops.linear'})
        layer = cls()
        scheme = 'AscendW8A8LinearMethod' if mode == 'static' else 'AscendW8A8DynamicLinearMethod'
        layer.scheme = type(scheme,(),{'__module__':'vllm_ascend.quantization.methods.w8a8.fixture'})()
        layer.quant_method = SimpleNamespace(apply=lambda:None)
        layer.weight_scale = torch.nn.Parameter(torch.tensor([.5],dtype=torch.bfloat16))
        layer.weight = torch.nn.Parameter(torch.tensor([[2],[1]],dtype=torch.int8),requires_grad=False)
        return torch.nn.Sequential(layer)

    def producer(self, x, mode, fused):
        torch = cpu.torch
        sx = torch.tensor([.5],dtype=torch.bfloat16)
        zero = torch.zeros_like(sx)
        if fused:
            residual,gamma = torch.zeros_like(x),torch.ones(x.size(1),dtype=x.dtype)
            if mode == 'dynamic':
                y,_,_,scale,_ = torch.ops.npu.npu_add_rms_norm_dynamic_quant(x,residual,gamma,output_mask=[True,False])
                return y,scale
            y,_,_ = torch.ops.npu.npu_add_rms_norm_quant(x,residual,gamma,sx,zero)
            return y,None
        if mode == 'dynamic':
            return torch.ops.npu.npu_dynamic_quant(x,dst_type=torch.int8)
        return torch.ops.vllm.quantize(x,sx,1/sx,zero),None

    def capture(self, mode, *, split=False, fused=False, stale_scale=False, fault=False, repeat=False):
        from verification.runtime.capture.diagnostic.seal import locate
        torch = cpu.torch
        model = self.model(mode)
        recorder = self.recorder(model,{'layers':[]},0)
        x = torch.tensor([[2.,1.],[0.,0.],[80.,-50.]],dtype=torch.bfloat16)
        bindings = [{},{}] if split else [{}]
        self.run_part(recorder,bindings[0],lambda:torch.ops.migration_diag.edge([x],'0','input',''))
        q,s = self.run_part(recorder,bindings[0],lambda:self.producer(x,mode,fused))
        actual_scale = s.clone() if stale_scale else s
        deq = model[0].weight_scale if mode == 'dynamic' else model[0].weight_scale.detach() * .5

        def consume():
            y = torch.ops.npu.npu_quant_matmul(q,model[0].weight,deq,pertoken_scale=actual_scale,
                                              output_dtype=torch.bfloat16)
            torch.ops.migration_diag.edge([y],'0','output','tensor')

        self.run_part(recorder,bindings[-1],consume)
        if fault:
            operations = bindings[-1]['diagnostic']['events']
            next(event for event in operations if event['side']=='w8a8_output'
                 and event['operator']=='npu.npu_quant_matmul.default')['fields']['output'][0] += 4
        graph = 'PIECEWISE' if split else 'FULL'
        frame = {'forward_id':'accepted','count':2,'graph_mode':graph}
        recorder.start(self.folder,frame,{'level':'L0','targets':[],'w8a8_mode':mode})
        for i,binding in enumerate(bindings):
            recorder.replayed({'binding':binding,'graph_id':f'piece-{i}','ordinal':2})
        recorder.finish()
        row, = frame['tensors']
        if repeat:
            return self.repeat_capture(recorder,frame,row,bindings)
        return locate(row,self.folder),frame

    def repeat_capture(self, recorder, origin, row, bindings):
        from verification.runtime.capture.diagnostic.seal import seal_graph_row
        folder = self.folder/'L1'
        folder.mkdir()
        frame = {**origin,'forward_id':'accepted-again'}
        target = {key:row[key] for key in ('rank','module_path','occurrence','input_sha256')}
        record = bindings[-1]['diagnostic']['events']
        output = next(e for e in record if e['side']=='w8a8_output' and e['operator']=='npu.npu_quant_matmul.default')
        # Simulate the next native replay writing new values to the persistent observation buffer.
        output['fields']['output'][0] += 4
        recorder.start(folder,frame,{'level':'L1','targets':[target],'w8a8_mode':row['w8a8']['mode']})
        for index,binding in enumerate(bindings):
            recorder.replayed({'binding':binding,'graph_id':f'piece-{index}','ordinal':3})
        recorder.finish()
        captured, = frame['tensors']
        return seal_graph_row(captured,folder,frame['forward_id']),frame

    def run_part(self, recorder, binding, action):
        token = self.capturing.set(binding)
        try:
            with recorder.dispatch():
                return action()
        finally:
            self.capturing.reset(token)

    def evaluate(self,row):
        from comparison.npu_cpu.w8a8.graph import evaluate
        thresholds = ({'bfloat16':{'atol':.01,'rtol':.016},'float32':{'atol':1e-5,'rtol':1e-5}},{})
        return evaluate(row,thresholds,cpu.torch)[0]

    def test_cross_segment_padding_and_fault(self):
        row,frame = self.capture('dynamic',split=True,fault=True)
        self.assertEqual(frame['tensor_errors'],[])
        self.assertEqual(row['execution']['kind'],'cross_segment')
        self.assertEqual(row['w8a8']['quantize']['token_scale']['shape'],[2])
        self.assertEqual(row['w8a8']['matmul']['weight']['shape'],[2,1])
        quant,gemm = self.evaluate(row)
        self.assertEqual((quant['status'],quant['execution']['graph_id']),('pass','piece-0'))
        self.assertEqual((gemm['status'],gemm['execution']['graph_id']),('numeric_error','piece-1'))

    def test_stale_scale_remains_missing_while_gemm_is_compared(self):
        row,_ = self.capture('dynamic',split=True,stale_scale=True)
        quant,gemm = self.evaluate(row)
        self.assertEqual(quant['status'],'missing_evidence')
        self.assertIn('来源不同',quant['slots'][0]['reason'])
        self.assertEqual(gemm['status'],'pass')

    def test_static_add_rms_norm_quant(self):
        row,_ = self.capture('static',fused=True)
        quant,gemm = self.evaluate(row)
        self.assertEqual((quant['kind'],quant['status'],gemm['status']),('backend_boundary','pass','pass'))
        self.assertEqual(quant['unobserved_intermediates'],['rms_norm_output'])

    def test_dynamic_add_rms_norm_quant(self):
        row,_ = self.capture('dynamic',fused=True,split=True)
        quant,gemm = self.evaluate(row)
        self.assertEqual((quant['kind'],quant['status'],gemm['status']),('backend_boundary','pass','pass'))

    def test_l1_reads_new_replay_and_seals_native_argument_dtype(self):
        import json
        row,frame = self.capture('dynamic',split=True,repeat=True)
        self.assertFalse(frame['tensor_errors'])
        quant,gemm = self.evaluate(row)
        self.assertEqual((quant['status'],gemm['status']),('pass','numeric_error'))
        self.assertEqual(gemm['execution']['ordinal'],3)
        native = json.loads(Path(row['dump_json']['path']).read_text())['data']
        args = native['NPU.npu_quant_matmul.1.forward']['input_kwargs']
        self.assertEqual(args['output_dtype'],{'type':'torch.dtype','value':'torch.bfloat16'})

    def test_missing_snapshot_cannot_pair_with_a_different_call(self):
        from verification.runtime.capture.adapters.aclgraph.diagnostic.quantization.export import Calls
        source = {'kind':'graph','graph_id':'g','ordinal':1}
        op = 'npu.npu_quant_matmul.default'
        events = [(source,{'side':'w8a8_input','call_id':object(),'operator':op}),
                  (source,{'side':'w8a8_output','call_id':object(),'operator':op})]
        self.assertFalse(Calls(events).by_output)

    def test_tp2_row_graph_binds_local_gemm_through_collective(self):
        call = self.tp_graph('row', 'static')
        self.assertEqual(call['tp']['input_partition'], [2,4])
        self.assertEqual(call['collective']['members'], [0,1])
        self.assertEqual(call['collective']['input']['value_sha256'], call['matmul']['output']['value_sha256'])
        self.assertNotEqual(call['collective']['output']['value_sha256'], call['matmul']['output']['value_sha256'])

    def test_tp2_piecewise_column_gathers_the_local_gemm(self):
        call = self.tp_graph('column', 'dynamic', split=True)
        self.assertEqual(call['tp']['output_partition'], [[1,2]])
        self.assertEqual(call['quantize']['execution']['graph_id'], 'rank1-graph-0')
        self.assertEqual(call['collective']['execution']['graph_id'], 'rank1-graph-2')
        self.assertEqual(call['collective']['output']['shape'], [1,2])

    def test_tp2_wrong_group_keeps_local_gemm_but_excludes_communication(self):
        call = self.tp_graph('row', 'static', group_name='foreign:0')
        self.assertIn('实际 TP 组不符', call['collective_issue'])
        self.assertIn('matmul', call)
        self.assertNotIn('collective', call)

    def test_tp2_healthy_peer_seals_only_communication_operands(self):
        call = self.tp_graph('row', 'dynamic', split=True, peer=True)
        self.assertEqual(set(call['matmul']), {'output','execution'})
        self.assertNotIn('quantize', call)
        self.assertEqual(call['collective']['execution']['ordinal'], 3)

    def test_tp2_cpu_proof_rejects_a_collective_from_the_wrong_rank(self):
        from comparison.npu_cpu.aclgraph.proof import validate_w8a8_rows
        source = {'kind':'graph','graph_id':'rank1','ordinal':2}
        peer = {'rank':0,'forward_id':'accepted',
                'w8a8':{'graph':'FULL','mode':'static','collective':{'execution':source}}}
        row = {'rank':1,'forward_id':'accepted','w8a8':{'graph':'FULL','mode':'static'},
               'w8a8_collective_peers':[peer]}
        ranks = [{'rank':rank,'replays':[{'graph_id':f'rank{rank}','ordinal':2}]} for rank in range(2)]
        capture = {'modules':[row],'forward_id':'accepted','w8a8_mode':'static'}
        with self.assertRaisesRegex(ValueError, '实际 rank 图位置'):
            validate_w8a8_rows(capture,'FULL',ranks)
        peer['w8a8']['collective']['execution'] = {**source,'graph_id':'rank0'}
        validate_w8a8_rows(capture,'FULL',ranks)

    def tp_graph(self, kind, mode, *, split=False, group_name='tp:0', peer=False):
        from unittest.mock import patch
        from verification.runtime.capture.diagnostic.seal import locate
        torch = cpu.torch
        vllm = self.library('vllm')
        vllm.define('all_reduce(Tensor tensor, str group_name) -> Tensor')
        vllm.impl('all_reduce', lambda tensor, group_name: tensor + 1, 'CPU')
        vllm.define('all_gather(Tensor tensor, int dim, int world_size, str group_name) -> Tensor')
        vllm.impl('all_gather', lambda tensor, dim, world_size, group_name: torch.cat([tensor]*world_size, dim), 'CPU')
        model = self.model(mode)
        layer = model[0]
        type(layer).__name__ = 'AscendRowParallelLinear' if kind == 'row' else 'AscendColumnParallelLinear'
        layer.tp_rank, layer.tp_size = 1, 2
        layer.input_size_per_partition, layer.output_partition_sizes = 2, [1]
        layer.input_size, layer.output_size = (4,1) if kind == 'row' else (2,2)
        layer.input_is_parallel = layer.reduce_results = kind == 'row'
        layer.gather_output = kind == 'column'
        layer.bias, layer.return_bias, layer.skip_bias_add = None, False, False
        recorder = self.recorder(model, {'layers':[]}, 1, tp_size=2)
        bindings = [{},{},{}] if split else [{}]*3

        def quantize():
            x = torch.tensor([[2., 1.]], dtype=torch.bfloat16)
            torch.ops.migration_diag.edge([x], '0', 'input', '')
            return self.producer(x, mode, False)

        def communicate():
            if kind == 'row':
                output = torch.ops.vllm.all_reduce(local, group_name)
            else:
                output = torch.ops.vllm.all_gather(local, -1, 2, group_name)
            torch.ops.migration_diag.edge([output], '0', 'output', 'tensor')

        group = SimpleNamespace(unique_name='tp:0', ranks=[0, 1], rank_in_group=1, world_size=2)
        with patch('verification.runtime.capture.adapters.aclgraph.diagnostic.collectives.tp_group', return_value=group):
            q, scale = self.run_part(recorder, bindings[0], quantize)
            deq = layer.weight_scale.detach() if mode == 'dynamic' else layer.weight_scale.detach() * .5
            local = self.run_part(recorder, bindings[0], lambda:torch.ops.npu.npu_quant_matmul(
                q, layer.weight, deq, pertoken_scale=scale, output_dtype=torch.bfloat16))
            self.run_part(recorder, bindings[2], communicate)
        frame = {'forward_id':'accepted', 'rank':1, 'count':1, 'graph_mode':'PIECEWISE' if split else 'FULL'}
        recorder.start(self.folder, frame, {'level':'L0', 'targets':[], 'w8a8_mode':mode})
        for index,binding in enumerate(bindings if split else bindings[:1]):
            recorder.replayed({'binding':binding, 'graph_id':f'rank1-graph-{index}', 'ordinal':2})
        recorder.finish()
        row, = frame['tensors']
        if peer:
            return self.seal_peer(recorder,frame,row,bindings)
        return locate(row, self.folder)['w8a8']

    def seal_peer(self, recorder, frame, row, bindings):
        from verification.runtime.capture.diagnostic.seal import rank_rows
        from verification.runtime.capture.diagnostic.graph import bind_rows
        folder = self.folder/'peer'
        folder.mkdir()
        target = {key:row[key] for key in ('rank','module_path','occurrence','input_sha256')}
        plan = {'level':'L1','targets':[{**target,'rank':0}],'w8a8_peers':[target],'w8a8_mode':'dynamic',
                'original_graph_trace':True}
        frame = {**frame,'forward_id':'accepted-again','errors':[],'replay_errors':[]}
        replays = [{'binding':binding,'graph_id':f'rank1-graph-{index}','ordinal':3}
                   for index,binding in enumerate(bindings)]
        frame['replays'] = replays
        recorder.start(folder,frame,plan)
        for replay in replays:
            recorder.replayed(replay)
        recorder.finish()
        rows, gaps = rank_rows(folder,frame,folder,plan)
        self.assertFalse(gaps)
        bind_rows(frame,rows)
        row, = rows
        self.assertTrue(row['w8a8_peer'])
        return row['w8a8']

    def test_l1_reports_missing_and_reordered_piecewise_replays(self):
        from migration_contracts.graph_equivalence import compare
        from l0_fixture.graphs import put, trace
        import json

        def read(ref):
            return json.loads(Path(ref['path']).read_bytes())

        original = read(trace(self.folder,'PIECEWISE',{'prompt_token_ids':[10],'output_token_ids':[20]}))
        rank = original['forwards'][0]['ranks'][0]
        attempts = (rank['replays'][:1],list(reversed(rank['replays'])))
        for index,replays in enumerate(attempts):
            with self.subTest(replays=replays):
                origin = {**read(rank['source']),'replays':replays}
                changed = {**rank,'replays':replays,'source':put(self.folder/f'changed-{index}.json',origin)}
                rerun = {**original,'forwards':[{**original['forwards'][0],'ranks':[changed]}]}
                with self.assertRaisesRegex(ValueError,'有序子图结构'):
                    compare(original,rerun,1,True,read)
