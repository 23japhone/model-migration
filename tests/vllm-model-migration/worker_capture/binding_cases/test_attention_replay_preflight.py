"""Ascend 真实上下文允许空分层槽表；专项预检必须发生在模型请求之前。"""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
for skill in ('verify-agent', 'verify-agent-plus'):
    sys.path.insert(0, str(next((ROOT/'skills').rglob(skill+'/SKILL.md')).parent/'scripts'))

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, '需要 CPU PyTorch')
class AscendHistory(unittest.TestCase):
    def collect(self, start, count, layers, slots=None, blocks=(2, 0, 1)):
        from verification.runtime.capture.adapters.diagnostic.qwen3.history import collect
        name = 'model.layers.0.self_attn.attn'
        positions = list(range(start, start+count))
        active = [blocks[i//2]*2+i%2 for i in positions]
        meta = SimpleNamespace(seq_lens=torch.tensor([start+count]), num_actual_tokens=count,
                               slot_mapping=torch.tensor(active+[-1] if slots is None else slots),
                               block_tables=torch.tensor([blocks]), causal=True)
        key = torch.arange(12).reshape(3,2,1,2).bfloat16()
        module = SimpleNamespace(layer_name=name, kv_cache=(key, -key), num_kv_heads=1, head_size=2,
                                 impl=SimpleNamespace(use_bnsd_kv_cache=False))
        ctx = SimpleNamespace(attn_metadata={name:meta}, no_compile_layers={name:module})
        if layers is not None:
            ctx.slot_mapping = layers
        with patch.dict(sys.modules, {'vllm.forward_context':SimpleNamespace(get_forward_context=lambda:ctx)}):
            return collect(module,positions,lambda tensor:tensor.clone())

    def test_valid_rows_from_metadata_only_or_corresponding_layer(self):
        for mapping in ({}, None):
            self.assertEqual(self.collect(0,2,mapping)['key'].shape,(0,1,2))
        name = 'model.layers.0.self_attn.attn'
        for mapping in ({}, {name:torch.tensor([1,-1,-1])}):
            self.assertEqual(self.collect(3,1,mapping)['key'][:,0,0].tolist(),[8,10,0])

    def test_reject_missing_conflicting_and_invalid_addresses(self):
        for mapping,slots,blocks in [({'other':torch.tensor([1])},[1],[2,0]),
                                      ({'model.layers.0.self_attn.attn':torch.tensor([0])},[1],[2,0]),
                                      ({},[2],[2,0]), ({},[],[2,0]), ({},[1],[3,0])]:
            with self.subTest(mapping=mapping,slots=slots), self.assertRaises(ValueError):
                self.collect(3,1,mapping,slots,blocks)


class ReplayPreflight(unittest.TestCase):
    def test_worker_reports_import_and_each_layer_hook(self):
        from verification.runtime.capture.adapters.attention_replay.capability import capability
        from verification.runtime.capture.adapters.diagnostic.qwen3.descriptors import ATTENTION
        package, name = ATTENTION.rsplit('.',1)
        attention = type(name, (), {'__module__':package})

        class Backend:
            def reshape_and_cache(self):
                return DeviceOperator.reshape_and_cache()

        layers = [(f'model.layers.{i}.self_attn.attn', attention()) for i in range(40)]
        for _, module in layers:
            module.impl = Backend()
        model = SimpleNamespace(named_modules=lambda: layers)
        with patch.dict(sys.modules, {'mindie_debugger.precision':None}):
            self.assertIn('mindie_debugger',capability(model)['reason'])
        debugger = SimpleNamespace(MemoryWatchpoint=SimpleNamespace(watch=lambda:None, check=lambda:None))
        with patch.dict(sys.modules, {'mindie_debugger.precision':debugger}), patch.dict(
                globals(), {'DeviceOperator':SimpleNamespace(reshape_and_cache=lambda:None)}):
            self.assertEqual(len(capability(model)['hooks']),40)
            layers[-1][1].impl = object()
            self.assertIn(layers[-1][0],capability(model)['reason'])

    def test_check_rejects_old_workers_and_preserves_other_profiles(self):
        from verification.runtime.capture import session
        source = {'path':'/test/report','sha256':'a'*64}
        hints = {'rank':0,'pid':101,'tensor_alignment':True}
        req = {'operation':'check','source':source,'profile':'attention_replay'}
        for ready,profile,expected in [(hints,'attention_replay',3), (hints,'token_prediction',0),
                ({**hints,'attention_replay':{'status':'ready','hooks':{'layer':['reshape_and_cache']}}},
                 'attention_replay',0)]:
            with patch.object(session,'deployment',return_value=({}, {},{'config':source,'expected_ranks':1})), patch.object(
                    session,'probe_directory'), patch.object(session,'live',return_value=ready), patch.object(
                    session.token_prediction,'check_scheduling',return_value={}):
                code, result = session.run({**req,'profile':profile},None,'test')
            self.assertEqual(code,expected)
            if code:
                self.assertIn('101',result['reason'])

    def test_missing_dependency_blocks_before_generating(self):
        from precision import attention_replay as replay
        from precision.token_run.capture import TokenSchedulingBlocked
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            request = {'deployment':{'path':'/test/report','sha256':'a'*64},'output_index':0,'prompt':'test'}
            args = SimpleNamespace(plan=False,work_root=str(folder),run_id='test')
            inputs = {'model':{'root':'/weights','name':'qwen'}}
            with patch.object(replay,'prepare',return_value=('source',inputs,'model','0')), patch.object(
                    replay,'invoke',side_effect=TokenSchedulingBlocked('worker 10: No module named mindie_debugger')) as invoke, patch.object(
                    replay,'generate') as generate:
                code, result = replay.command(args,request)
            self.assertEqual(invoke.call_args.args[1]['profile'],'attention_replay')
            generate.assert_not_called()
            self.assertEqual((code,result['status']),(3,'blocked'))
            self.assertIn('mindie_debugger',result['reason'])
