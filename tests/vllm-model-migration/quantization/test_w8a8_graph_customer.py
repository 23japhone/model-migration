"""Resume the customer flow with an actual graph-evidence contract and CPU subprocess."""
from pathlib import Path
import unittest

from .test_w8a8_customer import cpu, declaration, get, gpu_bundle, material, predictions_for_phase, projection, put, runtime
from .test_w8a8_tp import row_members
from .test_w8a8_tp_customer import NPU_TP
from l0_fixture.graphs import trace


def graph_bundle(root, source, mode, *, fallback=False, topology=None):
    bundle = get(source)
    item, = bundle['cases']
    record = get(item['record'])
    topology = topology or {'tp_size':1,'devices':['0']}
    origin = trace(root, mode, record, size=topology['tp_size'])
    if fallback:
        execution = get(origin)
        execution['forwards'][0]['ranks'][-1]['mode'] = 'NONE'
        origin = put(Path(origin['path']),execution)
    record.update(graph_trace=origin,topology=topology)
    item['record'] = put(Path(item['record']['path']),record)
    review = get(item['review'])
    item['review'] = put(Path(item['review']['path']),{**review,'record_sha256':item['record']['sha256']})
    return put(Path(source['path']),bundle)


def cuda_graph_bundle(source, mode='PIECEWISE'):
    bundle = get(source)
    item, = bundle['cases']
    record = get(item['record'])
    folder = Path(item['record']['path']).parent
    sizes = {1,len(record['prompt_token_ids'])}
    record['gpu_engine'].update(vllm='0.20.2', compilation_config={'cudagraph_mode':mode,
                                                                  'cudagraph_capture_sizes':sorted(sizes)})
    record.update(graph_mode=mode,graph_forwards=[])
    count = 1 if mode == 'FULL' else 2
    for index, step in enumerate(record['native_forwards']):
        frame_ref = step['ranks'][0]
        frame_path = folder/frame_ref['path']
        accepted_path = folder/step['accepted']['path']
        accepted = get({'path':accepted_path})
        step['accepted']['sha256'] = put(accepted_path,{**accepted,'forward_index':index})['sha256']
        frame = get({'path':frame_path})
        descriptor = {'num_tokens':len(frame['input_ids']),'num_reqs':1,'uniform':index>0,
                      'has_lora':False,'num_active_loras':0}
        graph = {'mode':mode,'descriptor':descriptor,'replays':[
            {'ordinal':num,'graph_id':hex(1+count*int(index>0)+num),'piece_index':num,'piece_count':count}
            for num in range(count)]}
        frame.update(forward_index=index,graph_execution=graph)
        frame_ref['sha256'] = put(frame_path,frame)['sha256']
        raw = {key:value for key,value in frame.items() if key not in ('prediction','valid_count')}
        name = f'graph-{index}.json'
        ref = {**put(folder/name,raw),'path':name}
        record['graph_forwards'].append({'forward_id':step['forward_id'],'ranks':[ref]})
    item['record'] = put(Path(item['record']['path']),record)
    check = get(item['review'])
    item['review'] = put(Path(item['review']['path']),{**check,'record_sha256':item['record']['sha256']})
    return put(Path(source['path']),bundle)


def tp_rows(fixture, mode, graph, *, group_failure):
    rows = row_members(fixture, mode, bad_collective=group_failure, bad_gemm=not group_failure)
    for row in rows:
        prefix = 'rank-1-' if row['rank'] else ''
        start = {'kind':'graph','graph_id':prefix+'piece-0','ordinal':1}
        end = {**start, 'graph_id':prefix+'piece-1'} if graph == 'PIECEWISE' else start
        row['execution'] = {'kind':'cross_segment','input':start,'output':end} if start != end else start
        call = row['w8a8']
        call['graph'] = graph
        call['quantize']['execution'] = start
        call['matmul']['execution'] = end
        call['collective'].update(execution=end, group_name='tp:0')
        if group_failure and row['rank'] == 0:
            # Only rank 1 sees the communication discrepancy. Rank 0 must still contribute to L1.
            expected = fixture.tensor(cpu.torch.tensor([[2.5]], dtype=cpu.torch.bfloat16))
            row['output'] = call['collective']['output'] = expected
    return rows


@unittest.skipUnless(cpu.torch, '需要 CPU PyTorch')
class W8A8GraphCustomer(unittest.TestCase):
    def test_full_and_piecewise_prefill_and_decode(self):
        for graph in ('FULL','PIECEWISE'):
            for mode in ('static','dynamic'):
                for phase in ('prefill','decode'):
                    with self.subTest(graph=graph, mode=mode, phase=phase):
                        self.check_graph(graph, mode, phase)

    def check_graph(self, graph, mode, phase, *, cuda=False):
        flow = runtime.flow(self, declaration(mode), graph_mode=graph)
        first = flow.invoke([])
        npu,gpu = predictions_for_phase(flow.root, first['task_quality'][0]['report'], phase)
        npu = graph_bundle(flow.root,npu,graph)
        gpu = gpu_bundle(gpu,mode,flow.protocol['model_identity'])
        if cuda:
            gpu = cuda_graph_bundle(gpu)
        fault = 'quantize' if phase == 'prefill' else 'gemm'
        row = projection(material(self),mode,fault)
        row['execution'] = {'kind':'graph','graph_id':'piece-0','ordinal':1}
        row['w8a8']['graph'] = graph
        for boundary in ('quantize','matmul'):
            row['w8a8'][boundary]['execution'] = row['execution']
        cap = put(flow.root/'graph-fixture.json', {'modules':[row],'l1_modules':[row],'uncovered':[],
                                                  'topology':{'tp_size':1,'devices':['0']}})
        with runtime.enabled(flow,cap):
            result = flow.invoke([npu,gpu],previous=first,tensor_only=True)
        summary = result['alignment_summary']
        cases = summary['operator_tensor']['cases']
        self.assertEqual(len(cases),1,summary)
        case, = cases
        diag = get(case['diagnostic_request'])
        self.assertEqual(diag['model'].get('w8a8_mode'),mode)
        self.assertEqual(case['result'],'mismatch',case)
        l1, = case['l1']
        report = get(l1['api_report'])
        module, = report['modules']
        self.assertEqual(module['observed_execution']['device'],'cpu')
        failed, = report['failed_apis']
        self.assertEqual((failed['boundary'],failed['execution']['graph_id']),(fault,'piece-0'))

    def test_gpu_cuda_graph_can_use_a_different_mode_than_npu(self):
        self.check_graph('FULL','static','decode',cuda=True)

    def test_tp2_four_combinations_cover_prefill_and_decode(self):
        for graph in ('FULL','PIECEWISE'):
            for mode in ('static','dynamic'):
                for phase in ('prefill','decode'):
                    with self.subTest(graph=graph, mode=mode, phase=phase):
                        self.check_tp2_graph(graph, mode, phase)

    def test_tp2_gpu_graph_can_differ_from_npu(self):
        self.check_tp2_graph('PIECEWISE', 'dynamic', 'decode', cuda='FULL')
        self.check_tp2_graph('FULL', 'static', 'prefill', cuda='PIECEWISE')

    def check_tp2_graph(self, graph, mode, phase, *, cuda=None):
        flow = runtime.flow(self, declaration(mode), graph_mode=graph)
        first = flow.invoke([])
        npu, gpu = predictions_for_phase(flow.root, first['task_quality'][0]['report'], phase)
        gpu = gpu_bundle(gpu, mode, flow.protocol['model_identity'])
        if cuda:
            gpu = cuda_graph_bundle(gpu, cuda)
        group_failure = phase == 'prefill'
        rows = tp_rows(material(self), mode, graph, group_failure=group_failure)
        fixture = {'modules':rows,'l1_modules':rows,'uncovered':[],'topology':NPU_TP}
        capture = put(flow.root/'tp2-graph-fixture.json', fixture)
        npu = graph_bundle(flow.root, npu, graph, topology=NPU_TP)
        with runtime.enabled(flow, capture):
            result = flow.invoke([npu,gpu], previous=first, tensor_only=True)
        case, = result['alignment_summary']['operator_tensor']['cases']
        self.assertEqual(case['result'], 'mismatch', case)
        l1, = case['l1']
        self.assertEqual(l1['target']['rank'], 1)
        self.assertIn('api_report', l1, l1)
        report = get(l1['api_report'])
        module, = report['modules']
        self.assertEqual(module['observed_execution']['device'], 'cpu')
        fault, = report['failed_apis']
        if group_failure:
            self.assertEqual((fault['boundary'], fault['kind']), ('collective','distributed_api'))
            self.assertEqual([source['rank'] for source in fault['rank_executions']], [0,1])
            self.assertEqual([slot['result'] for slot in fault['slots']], ['pass','fail'])
        else:
            self.assertEqual((fault['boundary'], fault['rank']), ('gemm',1))

    def test_npu_fallback_preserves_quality_and_token_reports(self):
        flow = runtime.flow(self,declaration('static'),graph_mode='FULL')
        first = flow.invoke([])
        npu,gpu = predictions_for_phase(flow.root,first['task_quality'][0]['report'],'prefill')
        gpu = gpu_bundle(gpu,'static',flow.protocol['model_identity'])
        result = flow.invoke([graph_bundle(flow.root,npu,'FULL',fallback=True),gpu],previous=first,tensor_only=True)
        self.assertEqual(result['alignment_summary']['token_prediction']['result'],'mismatch')
        case, = result['alignment_summary']['operator_tensor']['cases']
        self.assertEqual(case['result'],'insufficient_evidence',case)
        self.assertIn('模式回退',case['reason'])

    def test_non_output_rank_graph_fallback_preserves_token_result(self):
        flow = runtime.flow(self,declaration('dynamic'),graph_mode='PIECEWISE')
        first = flow.invoke([])
        npu,gpu = predictions_for_phase(flow.root,first['task_quality'][0]['report'],'prefill')
        gpu = gpu_bundle(gpu,'dynamic',flow.protocol['model_identity'])
        npu = graph_bundle(flow.root,npu,'PIECEWISE',fallback=True,topology=NPU_TP)
        result = flow.invoke([npu,gpu],previous=first,tensor_only=True)
        summary = result['alignment_summary']
        self.assertEqual(summary['token_prediction']['result'],'mismatch')
        case, = summary['operator_tensor']['cases']
        self.assertEqual(case['result'],'insufficient_evidence',case)
        self.assertIn('模式回退',case['reason'])
