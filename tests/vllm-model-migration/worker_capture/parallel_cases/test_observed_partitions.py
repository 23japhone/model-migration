"""真实回调张量宽度相同也必须遵守实际模块的 rank、头编号和归约状态。"""
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

VERIFY = next((Path(__file__).resolve().parents[4]/'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))
from verification.runtime.capture.adapters.alignment.gate import TargetGate


def native_linear(name, **attrs):
    namespace = 'vllm.model_executor.layers.linear'
    cls = type(name, (torch.nn.Module,), {'__module__':namespace})
    sdk = sys.modules[namespace]
    setattr(sdk,name,cls)
    module = cls()
    module.quant_method = sdk.UnquantizedLinearMethod()
    for key,value in attrs.items():
        setattr(module, key, value)
    return module


class ObservedPartitions(unittest.TestCase):
    def setUp(self):
        sdk = SimpleNamespace(UnquantizedLinearMethod=type('UnquantizedLinearMethod', (), {}))
        self.enterContext(patch.dict(sys.modules, {'vllm.model_executor.layers.linear':sdk}))

    def run_gate(self, layer, module, tensor, layout, *, rank=1, world=2, side='npu', slot=('output',0), model=None):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        roles = {'input_args':'input','parameters':'weight','output':'output','post_input_args':'output'}
        call = {'id':'chosen', 'kind':'module', 'occurrence':0, side:{'owner':'model','name':layer},
                'slots':[{'id':'reviewed-name', side:list(slot), 'role':roles[slot[0]],
                          'tp_layout':{side:[layout]*world}}]}
        options = {'model':model} if model is not None else {}
        gate = TargetGate({'calls':[call], 'ranks':list(range(world))},folder,hardware=side,rank=rank,**options)
        proc = SimpleNamespace(api_parent_node={},module_node={})
        io = SimpleNamespace(args=(tensor,),kwargs={},output=tensor)
        name = f'Module.model.{layer}.{type(module).__name__}.forward.0'
        for phase in ('input','output'):
            gate.observe(phase,proc,name,module,os.getpid(),io)
        return gate

    def check(self, layer, module, shape, good, bad, **options):
        tensor = torch.zeros(shape)
        accepted = self.run_gate(layer,module,tensor,good,**options)
        self.assertEqual(accepted.errors, [])
        self.assertEqual(accepted.rows[0]['logical_partition'],good)
        rejected = self.run_gate(layer,module,tensor,bad,**options)
        self.assertEqual(rejected.rows, [])
        self.assertEqual(len(rejected.errors), 1)
        self.assertFalse(list(rejected.folder.glob('*.pt')))

    def test_same_width_wrong_column_rows_and_gather(self):
        m = native_linear('ColumnParallelLinear',tp_size=2,tp_rank=1,output_size=8,output_size_per_partition=4,
                          gather_output=False)
        actual = {'kind':'shard','axis':1,'global_size':8,'start':4,'stop':8}
        wrong = {**actual,'start':0,'stop':4}
        for side in ('gpu','npu'):
            self.check('proj',m,(1,4),actual,wrong,side=side)
        m.gather_output = True
        self.check('proj',m,(1,8),{'kind':'replicated'},{**wrong,'global_size':16,'stop':8})

    def test_same_width_wrong_qkv_replicas_and_tp_group(self):
        m = native_linear('QKVParallelLinear',tp_rank=3,tp_size=4,total_num_heads=8,num_heads=2,
                          total_num_kv_heads=2,num_kv_heads=1,num_kv_head_replicas=2,head_size=2,
                          v_head_size=2,gather_output=False)
        actual = {'kind':'packed_qkv','axis':1,'head_dim':2,'q':[6,7],'k':[1],'v':[1],
                  'num_q_heads':8,'num_kv_heads':2}
        self.check('qkv',m,(1,8),actual,{**actual,'k':[0],'v':[0]},rank=3,world=4)
        m.tp_rank = 1
        self.assertFalse(self.run_gate('qkv',m,torch.zeros(1,8),actual,rank=3,world=4).rows)

    def test_partial_and_replicated_layers(self):
        m = native_linear('RowParallelLinear',tp_size=2,tp_rank=1,input_size=8,input_size_per_partition=4,
                          input_is_parallel=True,reduce_results=False)
        partial = {'kind':'partial','axis':1,'start':4,'stop':8,'global_size':8,'reduction':'sum'}
        self.check('down',m,(1,16),partial,{'kind':'replicated'})
        m.reduce_results = True
        self.check('down',m,(1,16),{'kind':'replicated'},partial)
        self.check('rep',native_linear('ReplicatedLinear'),(1,16),{'kind':'replicated'},partial)

    def test_rank_local_input_weight_and_bias_select_physical_slot(self):
        m = native_linear('RowParallelLinear',tp_size=2,tp_rank=1,input_size=8,input_size_per_partition=4,
                          input_is_parallel=True,reduce_results=False)
        actual = {'kind':'shard','axis':1,'start':4,'stop':8,'global_size':8}
        m.weight = torch.nn.Parameter(torch.zeros(16,4))
        for path in (('input_args',0), ('post_input_args',0), ('parameters','weight')):
            self.check('down',m,(1,4),actual,{**actual,'start':0,'stop':4},slot=path)
        m.input_is_parallel = False
        self.check('down',m,(1,8),{'kind':'replicated'},{**actual,'start':0},slot=('input_args',0))
        m.bias = torch.nn.Parameter(torch.zeros(16))
        self.check('down',m,(1,8),{'kind':'replicated'},
                   {'kind':'shard','axis':0,'start':0,'stop':16,'global_size':32},slot=('parameters','bias'))

    def test_full_hidden_norm_and_reviewed_unknown_module(self):
        cls = type('RMSNorm',(torch.nn.Module,),{'__module__':'vllm.model_executor.layers.layernorm'})
        module = cls()
        module.weight = torch.nn.Parameter(torch.ones(4))
        model = SimpleNamespace(config=SimpleNamespace(hidden_size=4))
        shard = {'kind':'shard','axis':1,'start':4,'stop':8,'global_size':8}
        self.check('norm',module,(1,4),{'kind':'replicated'},shard,model=model,slot=('input_args',0))
        actual = self.run_gate('custom',torch.nn.Identity(),torch.zeros(1,4),shard)
        self.assertEqual(actual.errors, [])
        self.assertEqual(actual.rows[0]['logical_partition'],shard)
