"""检查跨轮请求的协议、完整采样参数以及实际调度器接受结果。"""
import importlib
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import sys
import json

VERIFY = next((Path(__file__).resolve().parents[3]/'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0,str(VERIFY))


class Requests(unittest.TestCase):
    def test_transport_options_and_clipped_budget(self):
        from verification.gpu_capture.offline.request import replay_generation,sampling
        case={'subset':'math','sample_id':1}
        raw={'temperature':0,'n':1,'stream':False,'max_tokens':64,'retries':1,'stop_seqs':['</s>'],
             'extra_body':{'chat_template_kwargs':{'enable_thinking':False},'stop_token_ids':[3]}}
        plan={'case':case,'protocol':{'generation_config':raw},'model_identity':'a'*64,
              'quality_report':{'sha256':'b'*64},'prompt_token_ids':[1,2]}
        row={**case,'prompt_token_ids':[1,2],'generation_config':{**raw,'max_tokens':32,'frequency_penalty':0.5}}
        frozen={'format':'gpu-token-collection-request-v1','quality_report_sha256':'b'*64,
                'model_identity':plan['model_identity'],'cases':[row]}
        config=sampling(replay_generation(plan,frozen))
        self.assertEqual((config['max_tokens'],config['frequency_penalty'],config['stop'],config['stop_token_ids']),
                         (32,0.5,['</s>'],[3]))
        row['generation_config']['max_tokens']=128
        with self.assertRaisesRegex(ValueError,'预算'):
            replay_generation(plan,frozen)

    def test_scheduler_broadcast_and_engine_drop(self):
        class Scheduler:
            def schedule(self):
                return NS(num_scheduled_tokens={'x':1})
            def update_from_output(self,schedule,model_output):
                return {0:NS(outputs=[NS(request_id='x',new_token_ids=self.accepted)])}
        name='verification.gpu_capture.offline.scheduler'
        with patch.dict(sys.modules,{'vllm.v1.core.sched.scheduler':NS(Scheduler=Scheduler)}):
            module=importlib.import_module(name)
            sys.modules.pop(name,None)
        with TemporaryDirectory() as tmp:
            active=Path(tmp)/'active.json'
            active.write_text(json.dumps({'folder':tmp,'trace_id':'trace'}))
            sched=module.CaptureScheduler()
            sched.requests={'x':NS(num_output_tokens=0)}
            with patch.dict(os.environ,{'VLLM_GPU_COLLECTION_ACTIVE':str(active)}):
                schedule=sched.schedule()
                self.assertEqual(pickle.loads(pickle.dumps(schedule)).gpu_collection,schedule.gpu_collection)
                sched.accepted=[]
                sched.update_from_output(schedule,NS(sampled_token_ids=[[9]]))
                self.assertFalse((Path(tmp)/'accepted-0.json').exists())
                sched.accepted=[7]
                sched.update_from_output(schedule,NS(sampled_token_ids=[[7]]))
                event=json.loads((Path(tmp)/'accepted-0.json').read_bytes())
                self.assertEqual(event,{**schedule.gpu_collection,'token_id':7})

class WeightLoader(unittest.TestCase):
    def test_forbids_dummy_and_unknown_weight_loaders(self):
        from verification.gpu_capture.offline.request import file_backed_loader
        for name in ('dummy','runai_streamer','some_external_plugin'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,'权重'):
                file_backed_loader(name)
        for name in ('auto','pt','safetensors'):
            file_backed_loader(name)

        from verification.gpu_capture.offline.driver import engine
        from verification.gpu_capture.offline.extension import gpu_engine
        with self.assertRaisesRegex(ValueError,'权重'):
            engine(Path('unused'),['0'],{'load_format':'dummy'})
        with self.assertRaisesRegex(ValueError,'权重'):
            gpu_engine(NS(load_config=NS(load_format='dummy')),None)
