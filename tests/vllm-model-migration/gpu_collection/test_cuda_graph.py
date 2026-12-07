"""只把实际完成的设备 replay 归给当前描述符、rank 和前向。"""
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

VERIFY = next((Path(__file__).resolve().parents[3]/'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))


@dataclass(frozen=True)
class Descriptor:
    num_tokens: int = 9


class Graph:
    def replay(self):
        return 41


class CudaGraph(unittest.TestCase):
    def exercise(self, mode, order):
        from verification.gpu_capture.graph.replay import observe
        desc = Descriptor()
        ctx = NS(batch_descriptor=desc, cudagraph_runtime_mode=NS(name=mode))
        graphs = [Graph(), Graph()]
        owners = [NS(runtime_mode=ctx.cudagraph_runtime_mode,
                     concrete_cudagraph_entries={desc:NS(cudagraph=g, batch_descriptor=desc)},
                     runnable=NS(piecewise_compile_index=i,total_piecewise_compiles=2))
                  for i,g in enumerate(graphs)]
        native = NS(get_forward_context=lambda:ctx,CUDAGraphWrapper=NS(_all_instances=owners),
                    torch=NS(cuda=NS(CUDAGraph=Graph)))
        with observe(native,mode) as evidence:
            for i in order:
                self.assertEqual(graphs[i].replay(),41)
        return evidence

    def test_concrete_replay_in_actual_order(self):
        result = self.exercise('PIECEWISE',[0,1])
        self.assertEqual(result['descriptor'],{'num_tokens':9})
        self.assertEqual([p['piece_index'] for p in result['replays']],[0,1])
        self.assertEqual([p['ordinal'] for p in result['replays']],[0,1])
        self.assertEqual(len({p['graph_id'] for p in result['replays']}),2)
        self.assertEqual(len(self.exercise('FULL',[0])['replays']),1)

    def test_missing_duplicate_and_out_of_order_replays(self):
        for mode,order in [('FULL',[]),('FULL',[0,1]),('PIECEWISE',[0]),('PIECEWISE',[1,0]),('PIECEWISE',[0,0])]:
            with self.subTest(mode=mode,order=order), self.assertRaises(ValueError):
                self.exercise(mode,order)


class GraphTimeline(unittest.TestCase):
    def test_tp_chunked_prefill_and_accepted_binding(self):
        import json
        from tempfile import TemporaryDirectory
        from verification.gpu_capture.graph.timeline import timeline
        from verification.gpu_capture.offline.package import ref
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            devices = ['4','7']
            options = {'graph_mode':'FULL','devices':devices,'trace_id':'current','prompt_token_ids':[2,5,3]}
            accepted = [{'trace_id':'current','internal_id':'q','forward_id':f'f{i}','forward_index':i,
                         'output_index':i-1,'token_id':7} for i in (1,2)]
            for rank,device in enumerate(devices):
                root = folder/f'rank-{rank}'
                root.mkdir()
                for i,(positions,ids) in enumerate((([0,1],[2,5]),([2],[3]),([3],[7]))):
                    row = {'trace_id':'current','internal_id':'q','forward_id':f'f{i}','forward_index':i,
                           'rank':rank,'device':device,'evidence_kind':'runtime','output_index':max(0,i-1),
                           'positions':positions,'input_ids':ids,'logits_indices':[len(ids)-1],
                           'graph_execution':{'mode':'FULL','descriptor':{'num_tokens':len(ids)},
                                              'replays':[{'ordinal':0,'graph_id':'local','piece_count':1,'piece_index':0}]}}
                    (root/f'graph-{i}.json').write_text(json.dumps(row))
                    if i:
                        (root/f'frame-{i-1}.json').write_text(json.dumps(row))
            summary = timeline(folder,options,accepted,[7,7],ref)
            self.assertEqual([e['forward_id'] for e in summary['graph_forwards']],['f0','f1','f2'])
            self.assertTrue(all(len(e['ranks']) == 2 for e in summary['graph_forwards']))
            path = folder/'rank-1'/'frame-0.json'
            corrupt = json.loads(path.read_text())
            corrupt['graph_execution']['replays'][0]['graph_id'] = 'other'
            path.write_text(json.dumps(corrupt))
            with self.assertRaisesRegex(ValueError, '预测前向'):
                timeline(folder,options,accepted,[7,7],ref)
            (folder/'rank-0'/'graph-1.json').unlink()
            with self.assertRaisesRegex(ValueError, '个数'):
                timeline(folder,options,accepted,[7,7],ref)


class GraphConfig(unittest.TestCase):
    def test_original_eager_and_graph_settings(self):
        from unittest.mock import patch
        from verification.gpu_capture.graph.config import graph_mode,worker_mode
        with patch('verification.gpu_capture.graph.config.version',return_value='0.20.2'):
            self.assertIsNone(graph_mode({}))
            config = {'compilation_config':{'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,9]}}
            self.assertEqual(graph_mode(config),'FULL')
            with self.assertRaisesRegex(ValueError, 'Token'):
                graph_mode(config,tensor=True)
        runner = NS(model_config=NS(enforce_eager=True))
        worker_mode(runner,{})
        with self.assertRaisesRegex(ValueError,'实际'):
            worker_mode(runner,{'graph_mode':'FULL'})

    def test_native_engine_rpc_failure_keeps_case_error_and_removes_active_request(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from verification.gpu_capture.offline.driver import replay
        methods = []
        def rpc(method, **kwargs):
            methods.append(method)
            if method == 'gpu_capture_arm':
                raise Exception('FULL_AND_PIECEWISE')
        sampling = NS(from_optional=lambda **kwargs:kwargs)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules,{'vllm':NS(SamplingParams=sampling)}):
            active = Path(tmp)/'active.json'
            options = {'trace_id':'t','folder':tmp}
            with self.assertRaisesRegex(RuntimeError,'FULL_AND_PIECEWISE'):
                replay(NS(collective_rpc=rpc),active,options,{})
            self.assertFalse(active.exists())
            self.assertEqual(methods,['gpu_capture_arm','gpu_capture_cancel'])
