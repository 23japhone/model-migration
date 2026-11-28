"""双 rank 合成原件经公开入口按逻辑范围配对。"""
from pathlib import Path
import copy
import json
import tempfile
import unittest

import torch

if __package__:
    from . import build_tensor_stage_fixture as f
else:
    import build_tensor_stage_fixture as f


VERSIONS = {'torch': 'fixture', 'vllm': 'fixture', 'msprobe': 'fixture'}
TOPOLOGY = {'gpu': {'tp_size': 2, 'devices': ['4','7']}, 'npu': {'tp_size': 2, 'devices': ['1','2']}}
SHARDS = [{'kind':'shard', 'axis':0, 'start':i, 'stop':i+1, 'global_size':2} for i in (0,1)]


def reference(path, obj, root):
    return {**f.put(path, obj), 'path': str(path.relative_to(root))}


def logical_values(layout):
    if layout['kind'] == 'packed_qkv':
        values = [base + head for part, base in (('q',10),('k',20),('v',30)) for head in layout[part]
                  for _ in range(layout['head_dim'])]
    elif layout['kind'] == 'heads':
        values = [head+1 for head in layout['heads'] for _ in range(layout['head_dim'])]
    else:
        values = [layout.get('start',0)+1]
    return torch.tensor(values,dtype=torch.float32)


def build_index(folder, plan_ref, side):
    folder.mkdir()
    plan = f.get(plan_ref)
    case = {key: plan[key] for key in ('case','model_identity','position','phase','prefix_token_ids','prompt_token_ids')}
    data = {**case, 'trace_id':side+'-trace', 'plan_sha256':plan_ref['sha256'], 'hardware':side,
            'evidence_kind':'synthetic', 'format':'tensor-capture-package-v2', 'ranks':[], 'forward_id':'schedule-'+side, 'world_size':len(plan['ranks']), 'output_rank':0}
    prediction = f.get(plan['predictions'][side])
    pos = plan['position']-1
    data['prediction'] = {k:prediction[k][pos] for k in ('raw_logits','processed_probs')}
    data['prediction']['token_id'] = prediction['output_token_ids'][pos]
    for rank, device in enumerate(plan['topology'][side]['devices']):
        sub = folder / str(rank)
        sub.mkdir()
        ident = {'hardware':side, 'plan_sha256':plan_ref['sha256'], 'rank':rank, 'forward_id':data['forward_id']}
        rows = []
        for slot in plan['calls'][0]['slots']:
            layout = slot['tp_layout'][side][rank]
            value = logical_values(layout)
            tensor = sub / (slot['id']+'.pt')
            torch.save(value, tensor)
            rows.append({'call':'add0', 'slot':slot['id'], 'ordinal':1, **f.bind(tensor), 'path':tensor.name,
                         'dtype':'float32', 'shape':list(value.shape), 'layout':'strided', 'logical_partition':layout,
                         'occurrence':0, 'scalar_args':{}, 'native_name':'Torch.add.0.forward',
                         'native_parent':'model.layers.0', 'argument':slot[side]})
        frame = {'mode':'eager', 'batch_size':1, 'rank':rank, 'world_size':len(plan['ranks']), 'device':device, 'synchronous':True,
                 'phase':case['phase'], 'output_index':pos, 'internal_id':side+'-engine-id',
                 'trace_id':data['trace_id'], 'positions':[len(case['prefix_token_ids'])-1],
                 'input_ids':case['prefix_token_ids'][-1:], 'logits_indices':[0], 'versions':VERSIONS}
        native = {**ident, 'format':'tensor-native-index-v1', 'tensors':rows, 'execution':frame}
        origin = {**frame, 'forward_id':ident['forward_id'], 'tensors':rows}
        if rank == 0:
            origin['prediction'] = data['prediction']
            accepted = {**{k:origin[k] for k in ('internal_id','output_index','forward_id')}, 'token_id':prediction['output_token_ids'][pos]}
            data['accepted'] = reference(folder/'accepted.json', accepted, folder)
        native['native_frame'] = reference(sub/'frame.json', origin, sub)
        native_ref = reference(sub/'native.json', native, sub)
        child = {**ident, **case, 'format':'tensor-bundle-v1', 'evidence_kind':'synthetic', 'trace_id':data['trace_id'],
                 'native_index':native_ref, 'tensors':rows}
        if rank == 0:
            child['prediction'] = data['prediction']
        data['ranks'].append({'rank':rank, 'forward_id':ident['forward_id'],
                              'package':reference(sub/'package.json', child, folder)})
    return f.put(folder/'index.json', data)


def edit_rank(index, rank, change):
    root = Path(index['path']).parent
    data = f.get(index)
    entry = data['ranks'][rank]
    path = root / entry['package']['path']
    child = json.loads(path.read_bytes())
    native_path = path.parent / child['native_index']['path']
    native = json.loads(native_path.read_bytes())
    change(child, native, path.parent)
    frame_path = path.parent / native['native_frame']['path']
    frame = json.loads(frame_path.read_bytes())
    frame['tensors'] = native['tensors']
    frame['forward_id'] = native['forward_id']
    entry['forward_id'] = child['forward_id']
    native['native_frame'] = reference(frame_path, frame, path.parent)
    child['native_index'] = reference(native_path, native, path.parent)
    entry['package'] = reference(path, child, root)
    return f.put(Path(index['path']), data)


class TensorParallelStage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        quality = f.quality_fixture(self.root)
        packages = [f.token_bundle(self.root, quality, side) for side in ('gpu','npu')]
        tok = f.stage(self.root, 'token', 'token', {'schema_version':'1.0', 'quality_report':quality,
                      'bundles':packages, 'token_alignment':{'raw_logits':{'atol':0},'processed_scores':{'atol':0}}})
        self.scope = f.get(f.common_scope(self.root))
        self.scope.update(topology=copy.deepcopy(TOPOLOGY), runtime_versions={s:VERSIONS for s in TOPOLOGY})
        for slot in self.scope['calls'][0]['slots']:
            slot['tp_layout'] = {'gpu':SHARDS, 'npu':SHARDS[::-1]}
        self.request = {'schema_version':'1.0', 'quality_report':quality, 'token_report':tok['token_report'],
                        'tensor_alignment':{'atol':0,'rtol':0}}
        self.count = 0

    def run_stage(self, evidence):
        self.count += 1
        req = {**self.request, 'evidence':evidence}
        return f.stage(self.root, 'tensor', 'third-'+str(self.count), req)

    def prepare(self):
        self.plan = self.run_stage([f.put(self.root/'scope.json', self.scope)])['plans'][0]
        plan = f.get(self.plan)
        self.assertEqual(plan.get('topology'), self.scope['topology'])
        size = plan['topology']['gpu']['tp_size']
        self.assertEqual(plan.get('ranks'), list(range(size)))
        self.assertEqual(plan['capture_mode']['world_size'], size)
        self.gpu, self.npu = [build_index(self.root / s, self.plan, s) for s in ('gpu','npu')]

    def compare(self, *evidence):
        result = self.run_stage([self.plan, *evidence])
        case = f.get(result['tensor_report'])['cases'][0]
        self.assertIn('comparison', case, case)
        return f.get(case['comparison'])

    def test_equal_shards_pair_by_logical_range_and_rank1_only_divergence_wins(self):
        self.prepare()
        report = self.compare(self.gpu, self.npu)
        self.assertEqual(report['result'], 'aligned', report)
        def outlier(child, native, folder):
            row = child['tensors'][-1]
            path = folder/row['path']
            torch.save(torch.tensor([13.]), path)
            row['sha256'] = f.bind(path)['sha256']
            native['tensors'] = child['tensors']
        self.gpu = edit_rank(self.gpu, 1, outlier)
        npu = f.get(self.npu)
        npu['ranks'] = npu['ranks'][:1]
        report = self.compare(self.gpu, f.put(Path(self.npu['path']),npu))
        self.assertEqual((report['result'], report['capture_status']), ('mismatch','incomplete'), report)
        self.assertEqual(report['largest_error']['ranks'], {'gpu':1,'npu':0})

    def test_valid_partial_gpu_drives_authorized_npu_capture_and_preserves_verdict(self):
        import sys
        from unittest.mock import patch
        sys.path.insert(0, str(f.STAGE.parent))
        self.addCleanup(sys.path.remove, str(f.STAGE.parent))
        from tensor_stage import runner

        self.prepare()
        self.request['native_request'] = {'protocol':f.get(self.plan)['protocol']}
        data = f.get(self.gpu)
        data['ranks'] = data['ranks'][:1]
        observed = f.put(Path(self.gpu['path']),data)
        def outlier(child,native,folder):
            row = child['tensors'][-1]
            path = folder/row['path']
            torch.save(torch.tensor([100.]), path)
            row['sha256'] = f.bind(path)['sha256']
            native['tensors'] = child['tensors']
        observed = edit_rank(observed,0,outlier)
        request = {**self.request, 'evidence':[self.plan,observed]}
        # 不完整原生请求将在测量 CLI 的输入校验退出，用于检查公开阶段确实启动了委托。
        attempt = self.run_stage([self.plan,observed])
        self.assertEqual(len(list(Path(attempt['manifest']).parent.rglob('tensor-run.request.json'))),1)
        receipt = f.put(self.root/'mock-measurement.json', {'evidence_kind':'synthetic'})
        with patch('tensor_stage.delegation.capture',return_value=(self.npu,receipt)) as capture:
            code, result = runner.run(request,str(self.root/'runs'),'partial','tensor')
        self.assertEqual(code,0)
        capture.assert_called_once()
        case = f.get(result['tensor_report'])['cases'][0]
        self.assertEqual((case['gpu_capture_status'],case['result'],case['npu_measurement']),('incomplete','mismatch',receipt))
        def mislabel(child,native,_):
            for row in child['tensors']:
                row['logical_partition'] = SHARDS[1]
            native['tensors'] = child['tensors']
        empty = edit_rank(observed,0,mislabel)
        with patch('tensor_stage.delegation.capture') as capture:
            _, result = runner.run({**request,'evidence':[self.plan,empty]},str(self.root/'runs'),'unusable','tensor')
        capture.assert_not_called()
        case = f.get(result['tensor_report'])['cases'][0]
        self.assertEqual(case['result'],'invalid_gpu')

    def test_four_ranks_packed_qkv_with_replicated_kv_heads_and_partial_sum(self):
        self.scope['topology'] = {side:{'tp_size':4,'devices':list('1357')} for side in TOPOLOGY}
        slots = self.scope['calls'][0]['slots']
        qkv = [{'kind':'packed_qkv','axis':0,'head_dim':2,'num_q_heads':4,'num_kv_heads':1,
                'q':[i],'k':[0],'v':[0]} for i in range(4)]
        heads = [{'kind':'heads','axis':0,'head_dim':1,'num_heads':4,'heads':[i]} for i in range(4)]
        partial = [{'kind':'partial','reduction':'sum','axis':1,'global_size':4,'start':i,'stop':i+1} for i in range(4)]
        for slot, descriptors in zip(slots, (qkv,heads,partial)):
            slot['tp_layout'] = {'gpu':descriptors,'npu':descriptors[::-1]}
        self.prepare()
        report = self.compare(self.gpu,self.npu)
        self.assertEqual(report['result'], 'aligned', report)
        pieces = report['calls'][0]['slots']
        self.assertEqual(sum(p['partition']['component'] == 'k' for p in pieces if p['partition']['kind'] == 'packed_qkv'),16)
        reduced = [p for p in pieces if p['partition']['kind'] == 'partial']
        self.assertEqual([p['ranks']['npu'] for p in reduced], [3,2,1,0])
        self.assertEqual(report['cpu_check']['result'], 'not_evaluated')

    def test_replicated_rank1_pair_exceeds_tolerance_only_against_opposite_rank1(self):
        for slot in self.scope['calls'][0]['slots']:
            slot['tp_layout'] = {side:[{'kind':'replicated'}]*2 for side in TOPOLOGY}
        self.request['tensor_alignment']['atol'] = 1
        self.prepare()
        def shifted(value):
            def change(child, native, folder):
                row = child['tensors'][-1]
                path = folder / row['path']
                torch.save(torch.tensor([value]),path)
                row['sha256'] = f.bind(path)['sha256']
                native['tensors'] = child['tensors']
            return change
        report = self.compare(edit_rank(self.gpu,1,shifted(2.)), edit_rank(self.npu,1,shifted(0.)))
        self.assertEqual(report['result'], 'mismatch')
        self.assertEqual(report['largest_error']['ranks'], {'gpu':1,'npu':1})

    def test_missing_duplicate_wrong_device_and_partition_identity_leave_gap(self):
        self.prepare()
        orig = f.get(self.gpu)
        for members in ([orig['ranks'][0]], [*orig['ranks'], orig['ranks'][1]]):
            with self.subTest(members=len(members)):
                src = f.put(self.root/'gpu/index.json', {**orig, 'ranks':members})
                self.assertEqual(self.compare(src,self.npu)['result'], 'insufficient_evidence')
        empty = f.put(self.root/'gpu/index.json', {**orig,'ranks':[]})
        case = f.get(self.run_stage([self.plan,empty,self.npu])['tensor_report'])['cases'][0]
        self.assertEqual(case['target_status'], 'not_evaluated')
        self.assertNotIn('comparison', case)
        self.gpu = f.put(self.root/'gpu/index.json',orig)
        src = edit_rank(self.gpu, 1, lambda child,native,_: native['execution'].update(device='4'))
        self.assertEqual(self.compare(src,self.npu)['result'], 'insufficient_evidence')
        def mislabel(child, native, _):
            native['execution']['device'] = '7'
            child['tensors'][-1]['logical_partition'] = SHARDS[0]
            native['tensors'] = child['tensors']
        src = edit_rank(src, 1, mislabel)
        self.assertEqual(self.compare(src,self.npu)['result'], 'insufficient_evidence')

    def test_mirror_scenarios_replay_gpu_prediction_and_preserve_source(self):
        import subprocess
        import sys
        self.prepare()
        for mode, verdict in (('match','aligned'),('rank1-mismatch','mismatch'),('missing-rank1','insufficient_evidence')):
            proc = subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('mirror_npu_tensor_package.py')),
                                   '--npu',self.npu['path'],'--plan',self.plan['path'],'--output',str(self.root/mode),
                                   '--mode',mode], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = self.compare(json.loads(proc.stdout), self.npu)
            self.assertEqual(report['result'], verdict, report)
            self.assertEqual(report['evidence_kind']['gpu'], 'synthetic')

    def test_crossed_scheduler_forward_isolated_to_that_rank(self):
        self.prepare()
        def crossed(child, native, _):
            child['forward_id'] = native['forward_id'] = 'another-schedule'
        report = self.compare(edit_rank(self.gpu, 1, crossed), self.npu)
        self.assertEqual(report['result'], 'insufficient_evidence', report)
        self.assertIn('forward', str(report['coverage']['gpu']['issues']))

    def replay_tokens(self, topology, engine=None):
        quality = self.request['quality_report']
        inputs = []
        for side in ('gpu','npu'):
            ref = f.token_bundle(self.root,quality,side)
            bundle = f.get(ref)
            source = bundle['cases'][0]['record']
            row = {**f.get(source), 'topology':topology[side]}
            if side == 'gpu' and engine is not None:
                row['gpu_engine'] = engine
            bundle['cases'][0]['record'] = f.put(Path(source['path']),row)
            inputs.append(f.put(Path(ref['path']),bundle))
        req = {'schema_version':'1.0','bundles':inputs,'quality_report':quality,
               'token_alignment':{'raw_logits':{'atol':0},'processed_scores':{'atol':0}}}
        self.request['token_report'] = f.stage(self.root,'token','engine-replay',req)['token_report']
        return f.get(self.request['token_report'])['cases'][0]

    def test_bound_second_pass_engine_identity_and_topology_are_frozen(self):
        engine = {'dtype':'float16','seed':3}
        self.replay_tokens(TOPOLOGY, engine)
        del self.scope['topology']
        result = self.run_stage([f.put(self.root/'scope.json',self.scope)])
        plan = f.get(result['plans'][0])
        self.assertEqual((plan['gpu_engine'],plan['topology']), (engine,TOPOLOGY))

    def test_missing_topology_for_parallel_layout_stays_unassessed(self):
        del self.scope['topology']
        result = self.run_stage([f.put(self.root/'scope.json',self.scope)])
        self.assertFalse(result['plans'])
        self.assertIn('rank', str(f.get(result['tensor_report'])['cases'][0]['scope_uncovered']))

    def test_coherently_reassigned_output_worker_is_not_the_pinned_executor_role(self):
        self.prepare()
        def assign_output(child, native, folder):
            file = folder / native['native_frame']['path']
            frame = json.loads(file.read_bytes())
            if child['rank'] == 0:
                child.pop('prediction')
                frame.pop('prediction')
            else:
                child['prediction'] = f.get(self.gpu)['prediction']
                frame['prediction'] = child['prediction']
            native['native_frame'] = reference(file,frame,folder)
        self.gpu = edit_rank(self.gpu,0,assign_output)
        self.gpu = edit_rank(self.gpu,1,assign_output)
        data = f.get(self.gpu)
        data['output_rank'] = 1
        case = f.get(self.run_stage([self.plan,f.put(Path(self.gpu['path']),data),self.npu])['tensor_report'])['cases'][0]
        self.assertEqual(case['target_status'], 'not_evaluated')
        self.assertIn('输出 rank', str(f.get(case['gpu_preflight'])['coverage']['gpu']['issues']))

    def test_wrong_accepted_prediction_and_moved_child_path_are_gaps(self):
        self.prepare()
        index = f.get(self.gpu)
        index['prediction']['token_id'] = 0
        bad = f.put(Path(self.gpu['path']), index)
        case = f.get(self.run_stage([self.plan,bad,self.npu])['tensor_report'])['cases'][0]
        self.assertEqual(case['target_status'], 'not_evaluated')
        self.assertIn('gpu_preflight', case)
        self.assertFalse(f.get(case['gpu_preflight'])['coverage']['gpu']['global_prediction_verified'])
        index['prediction']['token_id'] = 1
        index['ranks'][1]['package']['path'] = '../gpu/1/package.json'
        report = self.compare(f.put(Path(self.gpu['path']),index),self.npu)
        self.assertEqual(report['result'], 'insufficient_evidence')
        self.assertTrue(report['coverage']['gpu']['ranks']['1']['issues'])

    def test_unequal_tp_records_tensor_gap_before_measurement(self):
        self.scope['topology']['npu'] = {'tp_size':1, 'devices':['2']}
        prediction = self.replay_tokens(self.scope['topology'])
        self.assertEqual((prediction['result'], prediction['first_anomalous_token']), ('mismatch', 2))
        result = self.run_stage([f.put(self.root/'scope.json',self.scope)])
        case = f.get(result['tensor_report'])['cases'][0]
        self.assertFalse(result['plans'])
        self.assertEqual(result['target_status'], 'not_evaluated')
        self.assertEqual(case['topology'], self.scope['topology'])
        self.assertIn('GPU TP=2', case['reason'])
        self.assertIn('NPU TP=1', case['reason'])
