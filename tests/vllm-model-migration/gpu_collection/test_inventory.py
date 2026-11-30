"""按已核对的线性层和真实 TP 分区属性冻结本 rank 布局。"""
from types import SimpleNamespace as NS
import unittest
from pathlib import Path
import sys

VERIFY = next((Path(__file__).resolve().parents[3]/'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0,str(VERIFY))


class Layouts(unittest.TestCase):
    def test_packed_qkv_replicated_kv(self):
        from verification.runtime.capture.adapters.alignment.linear_inventory import linear_call
        m=NS(tp_size=4,tp_rank=1,head_size=2,v_head_size=2,total_num_heads=8,
             total_num_kv_heads=2,num_heads=2,num_kv_heads=1,num_kv_head_replicas=2,gather_output=False,
             weight=NS(shape=(8,16)),bias=None,skip_bias_add=False)
        args=(NS(shape=(3,16)),)
        row=linear_call('model.qkv',0,'QKVParallelLinear',m,args,NS(shape=(3,8)),1,4)
        packed=row['slots'][-1]['partition']
        self.assertEqual((packed['q'],packed['k'],packed['v']),([2,3],[0],[0]))
        self.assertEqual(packed['axis'],1)

    def test_row_partial_or_post_reduce(self):
        from verification.runtime.capture.adapters.alignment.linear_inventory import linear_call
        m=NS(tp_size=3,tp_rank=2,input_size=12,input_size_per_partition=4,reduce_results=False,
             input_is_parallel=True,weight=NS(shape=(5,4)),bias=None,skip_bias_add=False)
        row=linear_call('proj',0,'RowParallelLinear',m,(NS(shape=(1,4)),),NS(shape=(1,5)),2,3)
        self.assertEqual(row['slots'][0]['partition'],{'kind':'shard','axis':1,'start':8,'stop':12,'global_size':12})
        self.assertEqual(row['slots'][-1]['partition']['kind'],'partial')
        m.reduce_results=True
        row=linear_call('proj',0,'RowParallelLinear',m,(NS(shape=(1,4)),),NS(shape=(1,5)),2,3)
        self.assertEqual(row['slots'][-1]['partition'],{'kind':'replicated'})
