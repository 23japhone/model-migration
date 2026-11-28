"""离线验证同步 TP 定点采集的逐 rank 前向与真实接受事件的绑定。"""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from worker_capture.parallel_cases.test_tp_members import group
from worker_capture.session_fixture import deployment, isolated_bundle, public, write


def source(path):
    return json.loads(path.read_bytes())


class TargetSession:
    def __init__(self, root, cli, size, profile):
        self.root, self.cli = root, cli
        self.size, self.profile = size, profile
        topology, records = group(size)
        self.devices = [str(d['physical_id']) for d in topology['devices']]
        src, self.runtime = deployment(root, 'http://localhost:1', physical_devices=list(map(int, self.devices)))
        for rank in range(size):
            role = f'worker-rank{rank}'
            write(self.runtime / (role + '.json'), {**source(self.runtime/'worker.json'), **records[role],
                  'mode':'eager', 'synchronous':True, 'token_prediction':True, 'tensor_alignment':True, 'vocab_size':3})
        write(self.runtime/'executor.json', records['executor'])
        self.session = self.call(dict(operation='begin', source=src, owner_pid=os.getpid()))['session']
        arm = dict(operation='arm', source=self.session, trace_id='t', native_id=1, sample_key=1, profile=profile)
        self.versions = dict(torch='t', vllm='v', msprobe='m')
        self.target = 0
        if profile == 'tensor_alignment':
            plan = self.make_plan()
            self.plan_ref = write(root/'plan.json', plan)
            arm['tensor_plan'] = self.plan_ref
        self.folder = self.runtime/self.call(arm)['directory']
        self.prompt, self.tokens = [0,0,1,2], [2,1]
        self.fids = []
        for step,(pos,count,idx) in enumerate([(1,2,None),(3,1,0),(4,1,1)]):
            self.add_frame(step,pos,count,idx)
        self.seal = self.reply()

    def call(self, request, code=0):
        proc, result = public(self.cli, self.root, request)
        if proc.returncode != code:
            raise AssertionError((proc.returncode, result, proc.stderr))
        return result

    def make_plan(self):
        layout = [{'kind':'replicated'} for _ in self.devices]
        slot = dict(id='x', role='output', npu=['output',0], tp_layout={'npu':layout, 'gpu':layout})
        call = dict(id='c', kind='module', occurrence=0, npu=dict(owner='m',name='l'), slots=[slot])
        topo = dict(tp_size=self.size, devices=self.devices)
        return dict(format='tensor-plan-v1', ranks=list(range(self.size)), topology={'npu':topo,'gpu':topo},
                    capture_mode={'world_size':self.size}, model_identity='1'*64, case=dict(subset='s',sample_id=1),
                    position=1, phase='prefill', prompt_token_ids=[0,0,1,2], prefix_token_ids=[0,0,1,2],
                    runtime_versions={'npu':self.versions}, calls=[call])

    def add_frame(self, step,pos,count,idx):
        fid = uuid4().hex
        self.fids.append(fid)
        plan = dict(request_id='t', internal_id='r', phase='prefill' if pos<4 else 'decode',
                    prompt_length=4, count=count, position=pos, ordinal=step, output_index=idx or 0,
                    schedule_id=uuid4().hex,forward_id=fid)
        write(self.folder/f'dispatch-{step}.json',plan)
        for rank in range(self.size):
            directory = self.folder/f'rank{rank}'
            frame = dict(**plan, dispatch=plan, rank=rank, profile=self.profile,
                         positions=list(range(pos,pos+count)), input_ids=(self.prompt+self.tokens)[pos:pos+count],
                         logits_indices=[count-1])
            write(directory/f'begin-{fid}.json',frame)
            if idx == self.target and self.profile == 'tensor_alignment':
                path = directory/'target-0.pt'
                path.write_bytes(bytes([rank]))
                row = dict(call='c',slot='x',path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           logical_partition={'kind':'replicated'})
                frame.update(targeted=True, tensors=[row],tensor_errors=[],native_step=17,versions=self.versions)
                write(directory/'target-frame.json',dict(forward_id=fid,plan_sha256=self.plan_ref['sha256']))
                (self.runtime/f'dump/native/step17/rank{rank}').mkdir(parents=True)
            if idx == 0 and self.profile == 'token_prediction':
                write(directory/'observed-inventory.json', dict(rank=rank,world_size=self.size,forward_id=fid,
                    internal_id='r',versions=self.versions,uncovered=[],calls=[dict(id='m.norm',kind='module',
                    occurrence=0,owner='m',name='norm',slots=[dict(id='x',role='input',path=['input_args',0],
                    partition={'kind':'replicated'})])]))
            write(directory/f'end-{fid}.json',{**frame,'status':'completed'})
            if rank == 0 and idx is not None:
                frame['candidate'] = self.tokens[idx]
                if self.profile == 'token_prediction' or idx == self.target:
                    values = [float(i == frame['candidate']) for i in range(3)]
                    for name in ('raw','processed_probs'):
                        path = directory/(fid+'-'+name+'.bin')
                        path.write_bytes(struct.pack('<3f',*values))
                        frame[name] = dict(file=path.name,size=3,dtype='float32')
                write(directory/(fid+'.json'),frame)
                write(directory/f'prediction-{idx}.json',frame)
                write(self.folder/f'accepted-{idx}.json', dict(forward_id=fid,internal_id='r',
                                                              output_index=idx,token_id=self.tokens[idx]))

    def reply(self):
        f = self.folder
        write(f/'request.json',dict(prompt_ids=self.prompt,internal_id='r',external_id='e'))
        write(f/'frontend.json',dict(trace_id='t',external_id='e',response_id='reply'))
        write(f/'frontend-end.json',dict(trace_id='t'))
        write(f/'engine-output.json',dict(external_id='e',prompt_ids=self.prompt,finish_reason='length',
                                          token_ids=self.tokens,finished=True))
        req = write(f/'http-request',dict(temperature=0,return_token_ids=True))
        write(f/'frontend-payload-digest.json',dict(http_sha256=req['sha256']))
        res = write(f/'http-response',dict(id='reply',choices=[dict(token_ids=self.tokens,finish_reason='length')]))
        return dict(operation='seal',source=self.session,trace_id='t',http=dict(request=req,response=res))


class PrecisionTP(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cli = isolated_bundle(self.root)

    def fixture(self,size,profile):
        root = self.root/uuid4().hex
        root.mkdir()
        return TargetSession(root,self.cli,size,profile)

    def test_tokens_and_target_packages_at_different_tp(self):
        for size in (2,4,8):
            for profile in ('token_prediction','tensor_alignment'):
                with self.subTest(size=size,profile=profile):
                    run = self.fixture(size,profile)
                    seal = run.call(run.seal)
                    if profile == 'token_prediction':
                        data = source(Path(seal['token_sample']['path']))
                        self.assertEqual(data['output_token_ids'],run.tokens)
                        self.assertEqual(data['topology'],dict(tp_size=size,devices=run.devices))
                        observed = source(Path(data['observed_inventory']['path']))
                        self.assertEqual(observed['versions'],run.versions)
                        self.assertEqual(observed['calls'][0]['slots'][0]['tp_layout'],[{'kind':'replicated'}]*size)
                        self.assertTrue(all((run.folder / row['path']).is_file() for row in data['raw_logits']))
                    else:
                        data = source(Path(seal['tensor_bundle']['path']))
                        self.assertEqual(data['format'],'tensor-capture-package-v2')
                        self.assertEqual(data['prediction']['token_id'],2)
                        self.assertTrue((run.folder/data['prediction']['raw_logits']['path']).is_file())
                        self.assertEqual([e['rank'] for e in data['ranks']],list(range(size)))
                        for e in data['ranks']:
                            self.check_child(run,e)

    def check_child(self, run, entry):
        path = run.folder/entry['package']['path']
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),entry['package']['sha256'])
        bundle = source(path)
        self.assertEqual(bundle['forward_id'],run.fids[1])
        rank = entry['rank']
        self.assertEqual('prediction' in bundle,rank == 0)
        native = source(path.parent/bundle['native_index']['path'])
        self.assertEqual(native['execution']['device'],run.devices[rank])
        self.assertEqual(native['execution']['world_size'],run.size)
        self.assertEqual(native['rank'],rank)
        self.assertEqual((path.parent/native['native_frame']['path']).is_file(), True)

    def test_unplanned_tensor_outside_rank_and_second_target_rejected(self):
        for issue in ('stray_tensor','two_targets','lost_rank'):
            with self.subTest(issue=issue):
                run = self.fixture(2,'tensor_alignment')
                if issue == 'stray_tensor':
                    spill = run.folder/'leaked/hidden.pt'
                    spill.parent.mkdir()
                    spill.write_bytes(b'unplanned')
                elif issue == 'two_targets':
                    extra = run.folder/'rank1'/('end-'+run.fids[0]+'.json')
                    write(extra,{**source(extra),'targeted':True})
                else:
                    (run.folder/'rank1'/('end-'+run.fids[1]+'.json')).unlink()
                run.call(run.seal,1)
                self.assertFalse((run.folder/'tensor-bundle.json').exists())

    def test_executed_full_hidden_rmsnorm_inventory_and_width_check(self):
        import torch
        from verification.runtime.capture.adapters.alignment.norm_inventory import norm_call
        module = torch.nn.Module()
        module.weight = torch.nn.Parameter(torch.ones(4))
        x, residual = torch.randn(2,4), torch.randn(2,4)
        row = norm_call('model.layers.1.input_layernorm',0,module,(x,residual),(x,residual),4)
        self.assertEqual([(s['id'],s['partition']) for s in row['slots']],
                         [(s,{'kind':'replicated'}) for s in ('x','residual','w','y','residual_out')])
        with self.assertRaises(ValueError):
            norm_call('model.norm',0,module,(x,),x,8)

    def test_each_rank_gates_only_last_prefill_chunk_in_shared_plan(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from verification.runtime.capture.adapters import state, worker
        run = self.fixture(4,'tensor_alignment')
        with patch.dict(os.environ, VERIFY_EAGER_ROOT=str(run.runtime)), \
                patch.object(worker.targeted, 'runtime_versions', return_value=run.versions), \
                patch.object(worker.targeted, 'check_observer'):
            for rank in range(4):
                directory = run.folder/f'rank{rank}'
                (directory/'target-frame.json').unlink()
                rec = object.__new__(worker.Recorder)
                rec.rank,rec.world_size = rank,4
                rec.debugger = Mock()
                rec.debugger.service.config.async_dump = False
                rec.debugger.service.current_iter = 2
                rec.prepare_probe = Mock(return_value=rec.debugger)
                req = SimpleNamespace(prompt_token_ids=run.prompt, output_token_ids=[])
                rec.runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=['r']),requests={'r':req},get_model=Mock())
                for step in range(2):
                    sched = source(run.folder/f'dispatch-{step}.json')
                    rec.select(SimpleNamespace(num_scheduled_tokens={'r':sched['count']},_verify_forward=sched))
                    ids = run.prompt[sched['position']:sched['position']+sched['count']]
                    positions = list(range(sched['position'],sched['position']+sched['count']))
                    rec.input_metadata = lambda xs,pos:rec.frame.update(input_ids=xs,positions=pos,logits_indices=[len(xs)-1],output_index=0)
                    rec.start(ids,positions)
                    rec.close()
                    self.assertEqual(rec.frame.get('targeted',False),step==1)
                rec.debugger.start.assert_called_once_with(model=rec.runner.get_model(), rank_id=rank)
                self.assertEqual(state.read(directory/'target-frame.json')['forward_id'],run.fids[1])

    def test_member_drift_or_accepted_event_mismatch_prevent_token_product(self):
        for changed in ('member','accepted','frame','shard','foreign_logits'):
            with self.subTest(changed=changed):
                run = self.fixture(2,'token_prediction')
                if changed == 'member':
                    path = run.runtime/'worker-rank1.json'
                    write(path,{**source(path),'pid':12345})
                if changed == 'accepted':
                    path = run.folder/'accepted-0.json'
                    write(path,{**source(path),'token_id':0})
                if changed == 'frame':
                    path = run.folder/'rank1'/('end-'+run.fids[1]+'.json')
                    write(path,{**source(path),'input_ids':[0]})
                if changed == 'shard':
                    path = run.folder/'rank0'/('prediction-0.json')
                    frame = source(path)
                    frame['raw']['size']=1
                    write(path,frame)
                    write(path.parent/(run.fids[1]+'.json'),frame)
                if changed == 'foreign_logits':
                    (run.folder/'rank1'/'wrong.bin').write_bytes(b'bad')
                run.call(run.seal,1)
                self.assertFalse((run.folder/'token-sample.json').exists())
