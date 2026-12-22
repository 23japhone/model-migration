"""评分绑定、混批重放及 GPU 原生多题评分的离线契约。"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration'
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'skills/vllm-migration-execute/skills/verify-agent/scripts'))
sys.path.insert(0, str(ROOT/'skills/vllm-precision-align/skills/verify-agent-plus/scripts'))

from precision.evidence import sha256, write
from precision.http_evidence import check_capture
from precision.quality.protocol import ref
from precision.token_run.workload import component, signature
from verification.gpu_capture.offline.workload import scheduler_options


class ScoredBatchTests(TestCase):
    def append(self, folder, rows, key, sample, response, status=200):
        path = folder / key
        path.mkdir()
        body = {'model':'test','messages':[{'role':'user','content':'same'}], 'max_tokens':8}
        result = {'id':response, 'choices':[{'text':'identical','finish_reason':'stop'}],
                  'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}}
        write(path/'request.bin', body)
        write(path/'response.bin', result)
        rows.append({'route':'/v1/chat/completions','method':'POST','sample_id':sample,'subset':'s',
                     'status':status,'errors':[] if status==200 else ['HTTP 503'],
                     'files':{str(p.relative_to(folder)):sha256(p) for p in path.iterdir()}})

    def test_retries_and_reverse_order_bind_actual_native_response(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root/'http-capture'
            folder.mkdir()
            records = []
            self.append(folder,records,'attempt0',0,'unsuccessful',503)
            self.append(folder,records,'attempt1',1,'scored-b')
            self.append(folder,records,'attempt2',0,'scored-a')
            write(folder/'index.json', {'requests':records,'errors':['HTTP 503']})
            task = {'batch_scope':{},'subset':'s','sample_ids':[0,1],'max_model_len':16}
            rows = [{'id':0,'response_id':'scored-a','prediction':'identical'},
                    {'id':1,'response_id':'scored-b','prediction':'identical'}]
            errors, digest = check_capture(root,{},rows,task)
            self.assertEqual(errors, [])
            self.assertEqual(len(digest), 64)
            rows[0]['response_id'],rows[1]['response_id'] = rows[1]['response_id'],rows[0]['response_id']
            self.assertTrue(check_capture(root,{},rows,task)[0])

    def test_replay_requires_frozen_peer_tokens_and_per_member_row(self):
        def step(target, peer):
            return {'phase':'decode','output_index':0,'members':[peer,target],'rows':[
                {'internal_id':peer,'token_range':[0,1],'input_ids':[19],'positions':[2],'logits_index':0},
                {'internal_id':target,'token_range':[1,2],'input_ids':[7],'positions':[3],'logits_index':1}]}
        first = {'forwards':[step('a','b')]}
        again = {'forwards':[step('x','y')]}
        names = {'x':'a','y':'b'}
        self.assertEqual(signature(first,{'a':'a','b':'b'}),signature(again,names))
        again['forwards'][0]['rows'][0]['input_ids'] = [8]
        self.assertNotEqual(signature(first,{'a':'a','b':'b'}),signature(again,names))
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            write(root/'trace.json', first)
            target = {'internal_id':'a','request':True,'trace':ref(root/'trace.json')}
            with self.assertRaisesRegex(ValueError, '同伴'):
                component([target],target)

    def test_gpu_policy_is_explicit_and_validated(self):
        self.assertEqual(scheduler_options({})['max_num_seqs'], 2)
        self.assertTrue(scheduler_options({'scheduling_mode':'async','max_in_flight':3})['async_scheduling'])
        for invalid in (None, {'max_in_flight':True}, {'scheduling_mode':'background'}):
            with self.assertRaises(ValueError):
                scheduler_options(invalid)
