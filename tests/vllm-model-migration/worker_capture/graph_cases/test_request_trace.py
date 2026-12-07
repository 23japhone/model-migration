"""正式图请求的 TP 准备、调度模式与回放轨迹契约。"""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[4]
VERIFY = ROOT / 'skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/scripts'
sys.path.insert(0, str(VERIFY))
from verification.runtime.capture import contract, session
from verification.runtime.capture.generation import token_prediction


class RequestTrace(unittest.TestCase):
    def test_tp_graph_prediction_has_verified_runtime_mode(self):
        request = {'worker_capture': {'adapter':'msprobe_pytorch_aclgraph','native_dump':False},
                   'npu':{'devices':[2,3]}, 'service':{'ownership':'owned','command':[
                   'vllm','serve','/model','--dtype','bfloat16','--no-async-scheduling',
                   '--no-enable-prefix-caching','--max-num-seqs','1','-tp','2','--compilation-config',
                   '{"cudagraph_mode":"FULL"}']}}
        contract.check_service(request)
        workers = [dict(rank=r, mode='aclgraph', synchronous=True, vocab_size=7, group_ranks=[0,1],
                        world_size=2, graph={'requested_mode':'FULL'},token_prediction=True) for r in (0,1)]
        ready = {**workers[0], 'rank_workers':workers,'output_rank':0}
        token_prediction.verify_worker(ready)
        workers[1]['mode'] = 'eager'
        with self.assertRaises(ValueError):
            token_prediction.verify_worker(ready)

    def test_graph_tp_keeps_engine_start_identity_across_arm_and_seal(self):
        from verification.runtime.capture.aclgraph.receipt import engine_binding, check_engine
        identity = {'pid':11, 'namespace':'pid:[5]', 'start_ticks':'100'}
        ready = {'mode':'aclgraph', 'rank_workers':[{},{}], 'engine_identity':identity}
        lease = engine_binding(ready)
        self.assertFalse(check_engine(lease,ready).get('service_errors'))
        changed = {**ready, 'engine_identity':{**identity,'start_ticks':'104'}}
        self.assertTrue(check_engine(lease,changed)['service_errors'])

    def test_read_by_actual_http_identity(self):
        session.validate({'operation':'graph-trace','source':{'path':'/deploy.json','sha256':'0'*64},
                          'response_id':'chatcmpl-user.0'})

    def test_trailing_dispatched_decode_does_not_claim_another_token(self):
        from verification.runtime.capture.aclgraph.trace import assemble
        from verification.runtime.capture.adapters import state
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            for fid, position, index in [('a'*32,0,0),('b'*32,1,1)]:
                step = {'internal_id':'id','forward_id':fid,'position':position,'count':1,
                        'output_index':index,'phase':'prefill' if index == 0 else 'decode'}
                state.write(folder / ('dispatch-'+fid+'.json'), step)
            state.write(folder / 'accepted-0.json', {'forward_id':'a'*32,'token_id':9})
            worker = {'rank':0}
            with patch('verification.runtime.capture.aclgraph.trace.rank_forward', side_effect=[
                    {'rank':0,'mode':'FULL','replays':[]}, FileNotFoundError('cancelled after stop')]):
                issues = []
                rows = assemble(folder, 'id', [9], worker, folder, issues=issues)
            self.assertEqual(issues, [])
            self.assertEqual([r['output_index'] for r in rows], [0,None])
            self.assertTrue(rows[1]['after_last_accepted'])

    def test_trace_requires_every_accepted_forward_on_every_rank(self):
        from verification.runtime.capture.aclgraph.trace import assemble
        from verification.runtime.capture.adapters import state
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            dispatch = {'internal_id':'engine-id','forward_id':'a'*32,'count':2,'position':0,
                        'output_index':0,'phase':'prefill'}
            state.write(folder / ('dispatch-'+dispatch['forward_id']+'.json'),dispatch)
            state.write(folder / 'accepted-0.json',{'forward_id':dispatch['forward_id'],'token_id':3})
            worker = {'rank':0,'pid':101,'graph':{'requested_mode':'FULL'}}
            ready = {**worker,'rank_workers':[worker,{**worker,'rank':1,'pid':102}]}
            def replay(rank, mode):
                graph_id = str(rank+1)*32
                graph = {'graph_id':graph_id,'mode':mode,'wrapper_id':'wrapper','descriptor':'two','capture_seconds':0.1}
                state.write(folder / ('graph-'+graph_id+'.json'),graph)
                state.write(folder / f"rank{rank}-{dispatch['forward_id']}.json",
                            {'rank':rank,'pid':101+rank,'batch_ids':['engine-id'],'step':dispatch,'graph_mode':mode,
                             'replay_errors':[],'replays':[{**graph,'ordinal':1}],'padded_tokens':2})
            replay(0, 'FULL')
            with self.assertRaises(FileNotFoundError):
                assemble(folder, 'engine-id', [3], ready, folder)
            replay(1, 'FULL')
            rows = assemble(folder, 'engine-id', [3], ready, folder)
            self.assertEqual([r['rank'] for r in rows[0]['ranks']], [0,1])
            self.assertEqual(rows[0]['output_index'], 0)
            replay(1, 'NONE')
            issues = []
            rows = assemble(folder, 'engine-id', [3], ready, folder, issues=issues)
            self.assertEqual(rows[0]['ranks'][1]['mode'], 'NONE')
            self.assertEqual([r['rank'] for r in issues], [1])
            with self.assertRaisesRegex(ValueError, '实际模式 NONE'):
                assemble(folder, 'engine-id', [3], ready, folder)
