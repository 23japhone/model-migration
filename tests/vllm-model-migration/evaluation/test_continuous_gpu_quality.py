"""经 GPU HTTP 入口准备多题会话，封存非零行的原生计分与逐 rank 原件。"""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

VERIFY = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/scripts'
sys.path.insert(0,str(VERIFY))
from verification.gpu_capture.http_quality.session import prepare, manifest_id, read
from verification.gpu_capture.http_quality.seal import seal
from verification.gpu_capture.record import write_json


def write_scores(native, messages):
    for kind in ('reviews','predictions','reports'):
        (native/kind/'model').mkdir(parents=True)
    summary = {'requested':2,'succeeded':2,'errored':0}
    write_json(native/'reports/model/bench.json', {'execution_summary':{**summary,'incomplete':False,'subsets':{'s':summary}}})
    for kind in ('predictions','reviews'):
        with (native/kind/'model/bench_s.jsonl').open('w') as stream:
            for i in (1,0):
                output = {'model':'served','id':f'response-{i}','choices':[{'message':messages[-1]}]}
                row = {'index':i,'messages':messages}
                if kind == 'predictions':
                    row['model_output'] = output
                else:
                    row['sample_score'] = {'sample_id':i,'score':{'status':'success','value':{'accuracy':i}}}
                stream.write(json.dumps(row)+'\n')


class GpuScoring(TestCase):
    def test_seal_second_case_uses_its_own_score_and_membership(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            files = {'config.json':'0'*64, 'model.safetensors':'1'*64}
            cases = [{'subset':'s','sample_id':f'question-{i}','prompt_token_ids':[i+3],
                      'generation_config':{'temperature':0,'max_tokens':1}} for i in range(2)]
            sample = root/'sample.json'
            write_json(sample,{'cases':cases,'model_files':files,'model_identity':manifest_id(files),
                               'continuous_batching':{'scheduling_mode':'async','max_in_flight':2}})
            session = root/'capture'
            setup = SimpleNamespace(sample=sample,mode='eager',runtime_model_files=None,output=session,devices=['0'])
            with patch('verification.gpu_capture.http_quality.session.uuid_mapping',return_value=['GPU-one']):
                launch = read(prepare(setup))
            self.assertIn('--async-scheduling',launch['arguments'])
            trace = session/'trace'
            member = sha256(b'response-1').hexdigest()
            folder = trace/member
            rank = folder/'rank-0'
            rank.mkdir(parents=True)
            msgs = [{'role':'user','content':'q'},{'role':'assistant','content':'answer'}]
            req = {'model':'served','messages':msgs[:-1],'temperature':0,'max_tokens':1}
            resp = {'model':'served','id':'response-1','choices':[{'message':msgs[-1],'finish_reason':'length'}],
                    'usage':{'prompt_tokens':1,'completion_tokens':1}}
            write_json(session/'http-second.json',{'request':req,'response':resp,'path':'/v1/chat/completions','status':200})
            write_json(trace/'executor.json',{'world_size':1,'output_rank':0})
            write_json(trace/'ready-0.json',{'rank':0,'versions':{},'gpu_engine':{},'uuid':'one'})
            write_json(folder/'scheduler.json',{'external_id':'response-1','internal_id':'internal','prompt_ids':[4]})
            identity = {'forward_id':'shared','output_index':0,'forward_index':0,'trace_id':member,'internal_id':'internal'}
            write_json(folder/'accepted-0.json',{**identity,'token_id':21})
            write_json(rank/'forward-shared.json',{**identity,'device':'0','rank':0,'batch_members':['peer',member],'batch_row':1,
                       'input_ids':[4],'positions':[0],'logits_indices':[0],'token_range':[2,3], 'packed_logits_index':2,'batch_num_tokens':3})
            write_json(rank/'candidate-shared.json',{'token_id':21})
            write_scores(root/'native',msgs)
            args = SimpleNamespace(capture=session,sample=sample,subset='s',dataset='bench',index=1,
                                   metric='accuracy',evalscope=root/'native')
            path = seal(args)
            report = read(path)
            self.assertEqual((report['workload_mode'],report['score'],report['sample_id']),('mixed',1,'question-1'))
            self.assertEqual(seal(args), path)
            resp['id'] = 'swapped'
            (session/'http-second.json').write_text(json.dumps({'response':resp}))
            with self.assertRaises(ValueError):
                seal(args)
