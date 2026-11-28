"""两个独立 CPU worker 进程运行定点钩子和真实 msProbe，验证可搬运子包。"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

VERIFY = next((Path(__file__).resolve().parents[3]/'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0,str(VERIFY))


def test_options(folder,rank_count):
    side = {'owner':'0','name':'Functional.linear'}
    layout = [{'kind':'replicated'} for _ in range(rank_count)]
    slot = {'id':'y','role':'output','gpu':['output',0],'npu':['output',0]}
    if rank_count > 1:
        slot['tp_layout'] = {'gpu':layout,'npu':layout}
    case = {'subset':'cpu','sample_id':'0'}
    plan = {'format':'tensor-plan-v1','case':case,'position':2,'phase':'decode','model_identity':'0'*64,
            'prompt_token_ids':[0,1],'prefix_token_ids':[0,1,1],
            'calls':[{'id':'linear','kind':'api','occurrence':0,'gpu':side,'npu':side,'slots':[slot]}]}
    return {'folder':str(folder),'devices':[str(i) for i in range(rank_count)],'prompt_token_ids':[0,1],'case':case,
            'plan':plan,'plan_sha256':hashlib.sha256(json.dumps(plan).encode()).hexdigest(),'trace_id':'cpu-trace',
            'versions':{'torch':'cpu','vllm':'fixture','msprobe':'test'}}


def worker(folder, rank, count):
    import torch
    from verification.gpu_capture.offline.worker import Recording
    opt = test_options(folder,count)
    model = torch.nn.Sequential(torch.nn.Linear(2,2,bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
    req = NS(prompt_token_ids=[0,1],output_token_ids=[],mm_features=[])
    runner = NS(device=torch.device('cpu'),get_model=lambda:model,requests={'q':req},
                input_batch=NS(req_ids=['q'],vocab_size=2,sampling_metadata=NS(all_greedy=True)),
                sampler=NS(greedy_sample=lambda x:x.argmax(-1)))
    runner._prepare_inputs=lambda: (torch.tensor([0]),None)
    runner._model_forward=lambda **kwargs:model(torch.tensor([[0.,1.]]))
    def execute(schedule):
        runner._prepare_inputs()
        step = len(req.output_token_ids)
        runner.execute_model_state=NS(logits=runner._model_forward(input_ids=torch.tensor([1]),positions=torch.tensor([1+step])))
    def sample():
        output=runner.sampler.greedy_sample(runner.execute_model_state.logits).item()
        req.output_token_ids.append(output)
        return NS(req_id_to_index={'q':0},sampled_token_ids=[[output]])
    runner.execute_model,runner.sample_tokens=execute,sample
    rec=Recording(runner,opt,rank)
    rec.install()
    try:
        for i in range(3):
            event={'internal_id':'q','trace_id':'cpu-trace','forward_id':f'shared-{i}','output_index':i}
            with torch.no_grad():
                runner.execute_model(NS(num_scheduled_tokens={'q':1},gpu_collection=event))
                runner.sample_tokens()
    finally:
        rec.close()


class NativeTP(unittest.TestCase):
    def check_single_physical_origin(self, package, options):
        from verification.runtime.capture.adapters.alignment.plan import validate_topology
        compare_scripts = next((Path(__file__).resolve().parents[3]/'skills').rglob('vllm-precision-compare/scripts/compare.py')).parent
        sys.path.insert(0, str(compare_scripts))
        self.addCleanup(sys.path.remove, str(compare_scripts))
        from comparison.evidence import read
        from comparison.tensor.native import execution_origin, relative_json
        plan = {**options['plan'], 'runtime_versions':{'gpu':options['versions']},
                'topology':{'gpu':{'tp_size':1,'devices':['0']},'npu':{'tp_size':1,'devices':['3']}}}
        validate_topology(plan,'gpu',['0'])
        bundle = read(str(package))
        index = relative_json(bundle,bundle.value['native_index'])
        origin = execution_origin(bundle,plan,index)
        self.assertEqual(origin['device'],'0')
        with self.assertRaisesRegex(ValueError,'设备'):
            validate_topology(plan,'gpu',['7'])
        plan['topology']['gpu']['devices'] = ['7']
        with self.assertRaisesRegex(ValueError,'device'):
            execution_origin(bundle,plan,index)
        index['execution']['device'] = '7'
        with self.assertRaisesRegex(ValueError,'前向'):
            execution_origin(bundle,plan,index)

    @unittest.skipUnless(importlib.util.find_spec('msprobe'),'未加载可选 msProbe')
    def test_single_and_parallel_rank_packages_survive_move(self):
        from verification.gpu_capture.offline.package import seal_tensor
        for count in (1,2):
            with self.subTest(count=count), TemporaryDirectory() as tmp:
                root=Path(tmp).resolve()/'capture'
                root.mkdir()
                opt=test_options(root,count)
                for i in range(3):
                    event={'internal_id':'q','trace_id':'cpu-trace','forward_id':f'shared-{i}','output_index':i,'token_id':1}
                    (root/f'accepted-{i}.json').write_text(json.dumps(event))
                env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)}
                for rank in range(count):
                    p=subprocess.run([sys.executable,'-B',__file__,'child',str(root),str(rank),str(count)],
                                     env=env,capture_output=True,text=True)
                    self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                response=NS(prompt_token_ids=[0,1],finished=True,outputs=[NS(token_ids=[1,1,1],finish_reason='length',stop_reason=None)])
                bundle,complete=seal_tensor(root,opt,response)
                self.assertTrue(complete)
                relative=bundle.relative_to(root)
                moved=Path(tmp).resolve()/'transferred'
                shutil.move(root,moved)
                data=json.loads((moved/relative).read_bytes())
                self.assertEqual(data['evidence_kind'],'synthetic')
                self.assertEqual(len(list(moved.rglob('*.bin'))),2)
                self.assertEqual(len(list(moved.rglob('*.pt'))),count)
                if count == 1:
                    self.check_single_physical_origin(moved/relative,opt)
                if count > 1:
                    self.assertEqual(data['output_rank'],0)
                    for row in data['ranks']:
                        child=json.loads((moved/row['package']['path']).read_bytes())
                        self.assertEqual(child['forward_id'], 'shared-1')
                        self.assertEqual(child['tensors'][0]['logical_partition'],{'kind':'replicated'})


if __name__ == '__main__' and sys.argv[1:2] == ['child']:
    worker(Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
