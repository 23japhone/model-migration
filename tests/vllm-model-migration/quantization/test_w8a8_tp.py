"""W8A8 local operands and communication are distinct TP comparisons."""
import sys
import unittest

from .test_w8a8_precision import cpu, material


sys.path.insert(0, str(cpu.REPO/'skills/vllm-model-migration/scripts'))
sys.path.insert(0, str(next((cpu.REPO/'skills').rglob('verify-agent/scripts/verify.py')).parent))


def row_members(fixture, mode, *, bad_collective=False, bad_gemm=False):
    torch = cpu.torch
    t = fixture.tensor
    bf = lambda value: t(torch.tensor(value, dtype=torch.bfloat16))
    full = bf([[2, -1, 1, 0]])
    total = 9. if bad_collective else (5. if bad_gemm else 2.5)
    result = bf([[total]])
    for rank, (x, codes, partial) in enumerate((
            ([2, -1], [4, -2] if mode == 'static' else [127, -64], 2),
            ([1, 0], [2, 0] if mode == 'static' else [127, 0], 3. if bad_gemm else .5))):
        xq = t(torch.tensor([codes], dtype=torch.int8))
        if mode == 'dynamic':
            qscale = t(torch.tensor([max(map(abs, x))/127]))
            factors = {'token_scale':qscale, 'deq_scale':bf([.5])}
            quant_params = {'token_scale':qscale}
            op = 'npu.npu_dynamic_quant.default'
        else:
            factors = {'deq_scale':bf([.25])}
            quant_params = {'input_scale':bf([.5]), 'reciprocal':bf([2]), 'zero_point':bf([0])}
            op = 'vllm.quantize.default'
        local = bf([[partial]])
        call = fixture.row('model.layers.0.down_proj', [full], {}, {}, result,
                           {'kind':'w8a8.linear'}, 'test.RowParallelLinear', rank=rank)
        call['forward_id'] = 'accepted-forward'
        call['w8a8'] = {'format':'w8a8-linear-call-v1','mode':mode,
                        'tp':{'format':'w8a8-tp-linear-v1','kind':'row','rank':rank,'size':2,
                              'input_size':4,'output_size':1,'input_partition':[rank*2,rank*2+2],
                              'output_partition':[[0,1]],'input_is_parallel':False,
                              'reduce_results':True,'gather_output':False,'skip_bias_add':False,
                              'return_bias':False,'bias':bf([1])},
                        'quantize':{'operator':op,'input':bf([x]),'output':xq,**quant_params},
                        'matmul':{'operator':'npu.npu_quant_matmul.default','input':xq,
                                  'weight':t(torch.tensor([[1],[0]],dtype=torch.int8)),
                                  'weight_layout':'ND','weight_scale':bf([.5]),'bias':bf([1]) if rank == 0 else None,
                                  'output_dtype':'bfloat16','output':local,**factors},
                        'collective':{'operator':'all_reduce','members':[0,1],'index':0,
                                      'input':local,'output':result}}
    return fixture.rows


@unittest.skipUnless(cpu.torch, '需要 CPU PyTorch')
class W8A8TensorParallel(unittest.TestCase):
    def test_local_k_quantization_and_group_sum(self):
        for mode in ('static','dynamic'):
            with self.subTest(mode=mode):
                fixture = material(self)
                fixture.size = 2
                row_members(fixture, mode)
                report = fixture.compare(forward_id='accepted-forward')
                self.assertEqual(report['result'], 'aligned', report['modules'])

    def test_bad_collective_retains_local_passes(self):
        fixture = material(self)
        fixture.size = 2
        row_members(fixture, 'dynamic', bad_collective=True)
        report = fixture.compare(forward_id='accepted-forward')
        self.assertEqual(report['result'], 'mismatch')
        row = report['modules'][0]
        self.assertEqual(row['failure_boundaries'], ['collective'])
        self.assertTrue(any(s['result'] == 'pass' and 'gemm' in s['slot'] for s in row['slots']))

    def test_missing_peer_reports_missing_communication(self):
        fixture = material(self)
        fixture.size = 2
        row_members(fixture, 'static').pop()
        report = fixture.compare(forward_id='accepted-forward')
        self.assertEqual(report['result'], 'insufficient_evidence')
        slots = report['modules'][0]['slots']
        self.assertTrue(any(s['result'] == 'pass' and 'gemm' in s['slot'] for s in slots))
        self.assertTrue(any(s['result'] == 'not_evaluated' and 'collective' in s['slot'] for s in slots))

    def test_numeric_error_is_rank_local_when_observed_collective_is_correct(self):
        fixture = material(self)
        fixture.size = 2
        row_members(fixture, 'dynamic', bad_gemm=True)
        report = fixture.compare(forward_id='accepted-forward')
        healthy, failed = report['modules']
        self.assertEqual(healthy['result'], 'pass')
        self.assertEqual(failed['failure_boundaries'], ['gemm'])
        self.assertEqual([row['rank'] for row in report['failed_modules']], [1])
        self.assertTrue(any(slot['result'] == 'fail' for slot in healthy['tp_module_reference']))

    def test_invalid_partitions_bias_and_collective_members(self):
        for bad in ('input_partition', 'bias_twice', 'wrong_member', 'wrong_input'):
            with self.subTest(bad=bad):
                fixture = material(self)
                fixture.size = 2
                first, second = row_members(fixture, 'static')
                call = second['w8a8']
                if bad == 'input_partition':
                    call['tp']['input_partition'] = [0,2]
                if bad == 'bias_twice':
                    call['matmul']['bias'] = first['w8a8']['matmul']['bias']
                if bad == 'wrong_member':
                    call['collective']['members'] = [0,2]
                if bad == 'wrong_input':
                    call['collective']['input'] = first['w8a8']['collective']['input']
                report = fixture.compare(forward_id='accepted-forward')
                self.assertEqual(report['result'], 'insufficient_evidence')
                self.assertFalse(report['failed_modules'])

    def test_packed_columns_confirm_logical_qkv_replication(self):
        from comparison.npu_cpu.w8a8.parallel import output_width
        from verification.runtime.capture.adapters.diagnostic.w8a8_tp import output_layout
        from types import SimpleNamespace
        module = SimpleNamespace(output_size=32, output_partition_sizes=[8,4,4],
                                 total_num_heads=4, total_num_kv_heads=1, head_size=4,
                                 v_head_size=4, num_kv_head_replicas=2, gather_output=False)
        layouts = [output_layout(module, 'qkv', rank, 2) for rank in (0,1)]
        self.assertEqual([layout['output_partition'] for layout in layouts],
                         [[[0,8],[16,20],[20,24]], [[8,16],[16,20],[20,24]]])
        tp = {**layouts[1], 'kind':'qkv','rank':1,'size':2}
        self.assertEqual(output_width(tp), 16)
        tp['output_partition'] = layouts[0]['output_partition']
        with self.assertRaisesRegex(ValueError, 'N 维'):
            output_width(tp)

    def test_column_all_gather_concatenates_in_rank_order(self):
        from verification.runtime.capture.adapters.diagnostic.snapshots import input_digest
        fixture = material(self)
        fixture.size = 2
        torch = cpu.torch
        rows = row_members(fixture, 'static')
        joined = fixture.tensor(torch.tensor([[1.,2.]], dtype=torch.bfloat16))
        quant = rows[0]['w8a8']['quantize']
        for rank, row in enumerate(rows):
            call = row['w8a8']
            call['tp'].update(kind='column', input_size=2, output_size=2, input_partition=[0,2],
                              output_partition=[[rank,rank+1]], gather_output=True, reduce_results=False, bias=None)
            row['args']['items'][0] = quant['input']
            call['quantize'] = quant
            call['matmul']['bias'] = None
            weights = [[2],[2]] if rank == 0 else [[2],[0]]
            local = fixture.tensor(torch.tensor([[rank+1.]], dtype=torch.bfloat16))
            call['matmul'].update(input=quant['output'], weight=fixture.tensor(torch.tensor(weights,dtype=torch.int8)),
                                  output=local)
            call['collective'].update(operator='all_gather', input=local, output=joined)
            row['output'] = joined
        # Supply the observed input digest for each changed local fixture.
            row['input_sha256'] = input_digest(row['args'],row['kwargs'])
        rows.reverse()
        report = fixture.compare(forward_id='accepted-forward')
        self.assertEqual(report['result'], 'aligned', report['modules'])

    def test_sealing_uses_the_peer_for_communication_without_reporting_it_as_failed(self):
        from migration_contracts.w8a8_tp import TARGET
        from verification.runtime.capture.diagnostic.w8a8 import attach
        fixture = material(self)
        first, second = row_members(fixture, 'dynamic')
        peers = [{name:row[name] for name in TARGET} for row in (first,second)]
        second['w8a8_peer'] = True
        selected, = attach({'w8a8_peers':peers}, [second,first])
        self.assertEqual(selected['rank'], 0)
        observed = selected['w8a8_collective_peers']
        self.assertEqual([row['rank'] for row in observed], [0,1])
        self.assertEqual(observed[1]['w8a8']['matmul'], {'output':second['w8a8']['matmul']['output']})
