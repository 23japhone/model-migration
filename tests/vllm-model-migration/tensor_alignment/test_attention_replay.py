"""定点重放接口与独立 KV 写后数据核对。"""
import json
import subprocess
import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
for skill in ('verify-agent', 'verify-agent-plus', 'vllm-precision-compare'):
    sys.path.insert(0, str(next((ROOT/'skills').rglob(skill+'/SKILL.md')).parent/'scripts'))

try:
    import torch
except ImportError:
    torch = None


class ReplayContract(unittest.TestCase):
    def test_public_validator_plan_requires_no_model_or_incident(self):
        cli = next((ROOT/'skills').rglob('verify-agent-plus/scripts/validator.py'))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve()
            request = directory/'input.json'
            request.write_text(json.dumps({'deployment':{'path':'/missing/report','sha256':'a'*64},
                                           'prompt':[11,22,33],'output_index':1}))
            result=subprocess.run([sys.executable,'-B',str(cli),'--action','attention-replay','--request',str(request),
                                   '--work-root',str(directory/'runs'),'--run-id','test','--plan'],capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)['status'],'not_run')
            self.assertFalse((directory/'runs').exists())

    def test_control_and_observed_share_payload_and_seal_real_http_pair(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        from precision import attention_replay as replay
        from precision.evidence import bound
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            payloads=[]
            operations=[]
            def generate(target,inputs,payload,trace=None):
                payloads.append((payload,trace))
                return {'prompt_token_ids':[11,22], 'token_ids':[71,92 if trace is None else 93]}, {'test':target.name}
            def invoke(target,message):
                operations.append(message)
                return {'receipt':'sealed'} if message['operation']=='seal' else {}
            with patch.object(replay,'session',return_value=nullcontext('lease')), patch.object(
                    replay,'invoke',side_effect=invoke), patch.object(replay,'generate',side_effect=generate):
                result=replay.capture(folder,{'prompt':'hi','output_index':1},'deployment',
                                      {'model':{'name':'qwen3'}},'a'*64,'7')
            self.assertEqual([r['operation'] for r in operations],['check','arm','seal'])
            self.assertEqual(bound(operations[1]['tensor_plan'])['prefix_token_ids'],[11,22,71])
            self.assertEqual(operations[2]['http'],{'test':'observed'})
            self.assertEqual(payloads[0][0],payloads[1][0])
            self.assertIsNone(payloads[0][1])
            self.assertEqual(payloads[1][1],operations[1]['trace_id'])
            self.assertFalse(result['tokens_match'])

    def test_action_accepts_fixed_prompt_without_customer_evidence(self):
        from precision.attention_replay import validate
        request = {'deployment': {'path':'/run/deployment.json', 'sha256':'a'*64},
                   'prompt':'What is seven plus one?', 'output_index':1}
        validate(request)
        for change in ({'output_index':True}, {'prompt':[]}, {'targets':[]}):
            with self.assertRaises(ValueError):
                validate({**request, **change})


@unittest.skipUnless(torch, '需要 CPU PyTorch')
class WrittenHistory(unittest.TestCase):
    def test_all_40_layers_prefill_and_decode_and_swapped_history(self):
        from attention_replay_fixture import example
        from comparison.npu_cpu.attention_replay import report
        for start,count in ((0,2),(3,1)):
            with self.subTest(start=start), TemporaryDirectory() as tmp:
                capture=example(Path(tmp).resolve(),start,count)
                result=report(capture,torch)
                self.assertEqual((result['result'],result['uncovered']),('aligned',[]))
                self.assertEqual(len(result['layers']),40)
                self.assertTrue(all(row['qwen3_attention']['result']==row['inner_attention']['result']=='pass'
                                    for row in result['layers']))
                self.assertFalse(any('mlp' in row['module_path'] for row in capture['modules']))
                if start:
                    first=capture['writes'][0]
                    first['key'],first['value']=first['value'],first['key']
                    bad=report(capture,torch)
                    self.assertEqual(bad['result'],'mismatch')
                    self.assertEqual(bad['layers'][0]['cache']['key']['first_position'],0)
                    self.assertEqual(bad['layers'][0]['inner_attention']['result'],'pass')

    def test_real_watchpoint_handles_changed_and_unchanged_strided_slots(self):
        try:
            from mindie_debugger.precision import MemoryWatchpoint
        except ImportError:
            self.skipTest('需要 MindIE Debugger')
        from verification.runtime.capture.adapters.attention_replay.watch import before_write, after_write
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots
        cache=torch.zeros(2,2,3,4,dtype=torch.bfloat16)
        args={'slot_mapping':torch.tensor([3,1]),'key_cache':cache,'value_cache':cache.clone(),'use_bnsd':True}
        with TemporaryDirectory() as tmp:
            snap=Snapshots(Path(tmp))
            _, handles=before_write(args,[0,1],MemoryWatchpoint)
            args['key_cache'][1,:,0].fill_(7)
            args['value_cache'][0,:,1].fill_(11)
            saved=after_write(handles,snap)
            for name,want in [('key',[7.,0.]),('value',[0.,11.])]:
                value=torch.load(Path(tmp)/saved[name]['path'],weights_only=True)
                self.assertEqual(value[:,0,0].tolist(),want)

    def test_backend_hooks_observe_each_writer_and_restore_the_instance(self):
        from contextlib import ExitStack, nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from qwen3_fixture import Attention
        from verification.runtime.capture.adapters.attention_replay import watch
        from verification.runtime.capture.diagnostic.attention_replay import writes
        try:
            from mindie_debugger.precision import MemoryWatchpoint
        except ImportError:
            self.skipTest('需要 MindIE Debugger')

        def write_cache(**kwargs):
            for side in ('key', 'value'):
                pages = kwargs[side+'_cache'].flatten(0,1)
                pages[kwargs['slot_mapping']] = kwargs[side]
            return 'written'

        class Backend:
            def do_kv_cache_update(self, **kwargs):
                return DeviceOperator.reshape_and_cache(**kwargs)
            reshape_and_cache = do_kv_cache_update

        attention = Attention(0)
        attention.impl = Backend()
        model = SimpleNamespace(named_modules=lambda: [(attention.layer_name,attention)])
        globals_ = {'DeviceOperator':SimpleNamespace(reshape_and_cache=write_cache)}
        with TemporaryDirectory() as tmp, patch.dict(globals(), globals_), patch.object(watch,'observer_only',nullcontext):
            folder = Path(tmp).resolve()
            for name in ('reshape_and_cache','do_kv_cache_update'):
                frame = {'forward_id':name,'positions':[0,1]}
                rec = SimpleNamespace(folder=folder,frame=frame)
                observer = watch.WriteObserver(rec)
                args = {'key_cache':attention.kv_cache[0], 'value_cache':attention.kv_cache[1],
                        'slot_mapping':torch.tensor([4,1]), 'use_bnsd':False}
                args['key'] = torch.full((2,2,4),7,dtype=torch.bfloat16)
                args['value'] = -args['key']
                with ExitStack() as stack:
                    observer.install(stack,model,MemoryWatchpoint)
                    self.assertEqual(getattr(attention.impl,name)(**args),'written')
                self.assertNotIn(name, vars(attention.impl))
                self.assertEqual(frame['attention_write_errors'],[])
                record, = frame['attention_writes']
                self.assertEqual((record['layer'],record['slots']), (attention.layer_name,[4,1]))
                for side in ('key','value'):
                    data = torch.load(Path(tmp)/('writes-'+name)/record[side]['path'],weights_only=True)
                    torch.testing.assert_close(data,args[side])
                frame.update(internal_id='example', rank=0, output_index=0, input_ids=[7,8], status='completed')
                origin = folder/('end-'+name+'.json')
                origin.write_text(json.dumps(frame))
                records, errors, frames = writes(folder, [origin], 'example', {'position':1, 'prefix_token_ids':[7,8]})
                self.assertEqual(errors, [])
                self.assertEqual(Path(frames[0]['path']), origin)
                self.assertEqual(records[0]['forward_id'], name)
                self.assertEqual(Path(records[0]['key']['path']).parent.name, 'writes-'+name)

    def test_public_cpu_comparison_verifies_source_frames(self):
        from attention_replay_fixture import example
        from precision.evidence import write
        from precision.quality.protocol import ref
        cli=next((ROOT/'skills').rglob('vllm-precision-compare/scripts/compare.py'))
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            capture=example(folder)
            def artifact(name,value):
                path=folder/(name+'.json')
                write(path,value)
                return ref(path)
            frames={row['forward_id']:row['positions'] for row in capture['writes']}
            capture['frames'] = [artifact('end-'+fid, {
                'forward_id':fid, 'positions':pos, 'rank':0, 'internal_id':'example', 'status':'completed',
                'attention_writes':[row for row in capture['writes'] if row['forward_id']==fid],
            }) for fid,pos in frames.items()]
            source={'path':'/test/deployment','sha256':'0'*64}
            plan={k:capture[k] for k in ('phase','prefix_token_ids')}
            plan.update(position=2,prompt_token_ids=[0,1,2],model_identity='a'*64,
                        topology={'npu':{'tp_size':1,'devices':['0']}},deployment=source)
            planned=artifact('plan',plan)
            capture.update(**plan,trace_id='test',runtime_versions={'torch':torch.__version__},
                           evidence_kind='synthetic',format='qwen3-attention-replay-capture-v1',
                           plan_sha256=planned['sha256'])
            package=artifact('capture',capture)
            receipt=artifact('receipt',{'source':source,'tensor_bundle':package,'trace_id':'test',
                                         'plan':planned,'profile':'tensor_alignment'})
            request=artifact('compare',{'receipt':receipt})
            def compare(name):
                output=folder/name
                cmd=[sys.executable,'-B',str(cli),'--action','attention-replay','--request',request['path'],
                     '--output',str(output)]
                result=subprocess.run(cmd,capture_output=True)
                self.assertEqual(result.returncode,0,result.stderr)
                return json.loads(output.read_bytes())
            self.assertEqual(compare('complete.json')['result'],'aligned')
            Path(capture['frames'][0]['path']).write_text('{}')
            partial=compare('partial.json')
            self.assertEqual(partial['result'],'incomplete')
            self.assertEqual(partial['layers'][0]['qwen3_attention']['result'],'pass')

    def test_writes_are_indexed_by_actual_slots_and_frame_positions(self):
        from verification.runtime.capture.adapters.attention_replay.watch import slot_views
        cache = torch.arange(3*2*4*2).reshape(3,2,4,2)
        slots = torch.tensor([9, 0])
        for cache_view, heads_first in ((cache,True), (cache.transpose(1,2),False)):
            rows = slot_views(cache_view, slots.tolist(), heads_first)
            torch.testing.assert_close(rows[0],cache[2,:,1])
            torch.testing.assert_close(rows[1],cache[0,:,0])
        with self.assertRaises(ValueError):
            slot_views(cache, [-1], True)

    def test_missing_corrupt_swapped_and_extra_current_row(self):
        from comparison.npu_cpu.attention_replay import compare_side
        from verification.runtime.capture.adapters.diagnostic.snapshots import Snapshots
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            snap=Snapshots(folder)
            def save(value):
                node=snap.tensor(value,True)
                node['path']=str(folder/node['path'])
                return node
            values=torch.arange(24).reshape(3,2,4).bfloat16()
            actual=save(values)
            records=[{'positions':[0,1],'slots':[4,5],'key':save(values[:2])},
                     {'positions':[2,3],'slots':[0,1],'key':save(torch.cat([values[2:],values[:1]]))}]
            layout={'blocks':[2,0],'page_size':2}
            def check(rows, expected=actual):
                return compare_side('key',expected,rows,layout,3,torch)
            self.assertEqual(check(records)['result'],'pass')
            self.assertEqual(check(records[:1])['result'],'incomplete')
            self.assertEqual(check(records+records[:1])['result'],'incomplete')
            changed=values.clone()
            changed[1,0,0]+=1
            self.assertEqual(check(records,save(changed))['first_position'],1)
            self.assertNotEqual(check(records,save(torch.cat([values,values[:1]])))['result'],'pass')
            wrong=[{**records[0],'slots':[5,4]},records[1]]
            self.assertNotEqual(check(wrong)['result'],'pass')
