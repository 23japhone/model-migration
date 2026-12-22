"""用 CPU 采集器生成可搬运的 GPU 原件，再从 Token 阶段的常规导入口复核。"""
import copy
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import unittest


class NativeTokenImport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name).resolve()
        scripts = next((Path(__file__).resolve().parents[3]/'skills').rglob('vllm-precision-align/scripts/precision.py')).parent
        sys.path.insert(0,str(scripts))
        self.addCleanup(sys.path.remove,str(scripts))
        from alignment.evidence import ref
        self.ref = ref
        self.source = self.workspace/'export'
        folder = self.source/'case-0'
        folder.mkdir(parents=True)
        fixture = runpy.run_path(str(Path(__file__).with_name('test_collector.py')))
        self.record = fixture['WorkerReplay']().replay(folder)
        self.case = {k:self.record[k] for k in ('subset','sample_id')}
        self.sha = '1'*64
        frozen = self.source/'request.json'
        self.put(frozen,{'format':'gpu-token-collection-request-v1','quality_report_sha256':self.sha,
                         'cases':[{**self.case,'prompt_token_ids':self.record['prompt_token_ids']}]})
        self.location = self.workspace/'restored'
        shutil.move(self.source,self.location)
        self.folder = self.location/'case-0'
        self.issued = self.ref(self.location/'request.json')

    def put(self,file,value):
        file.write_text(json.dumps(value),encoding='utf-8')
        return self.ref(file)

    def load_record(self, record=None, *, source=True):
        from token_stage.bundles import index_bundles
        data = self.record if record is None else record
        case = {**self.case, 'record':self.put(self.folder/'token-record.json',data)}
        case['record']['path'] = 'case-0/token-record.json'
        spec = {'format':'token-prediction-bundle-v1','quality_report_sha256':self.sha, 'hardware':'gpu',
                'cases':[case]}
        if 'evidence_kind' in data:
            spec['evidence_kind'] = data['evidence_kind']
        if source:
            spec['source'] = {**self.issued,'path':'request.json'}
        aliases = {('gpu',(self.case['subset'],self.case['sample_id']))}
        bundle = self.put(self.location/'token-bundle.json',spec)
        rows, gaps = index_bundles([bundle],self.sha,{k[1] for k in aliases},lambda:self.issued)
        return rows,gaps

    def assert_gap(self,record=None):
        rows,gaps = self.load_record(record)
        self.assertFalse(any(rows.values()),rows)
        self.assertTrue(gaps)
        return gaps

    def test_moved_native_export_and_corrupted_rank(self):
        rows,gaps = self.load_record()
        self.assertFalse(gaps)
        self.assertEqual(len(rows),1)
        rank = self.folder/self.record['native_forwards'][1]['ranks'][1]['path']
        rank.write_text('{}')
        self.assert_gap()

    def test_duplicate_prediction_rejected_on_export_and_import(self):
        from verification.gpu_capture.offline.package import frames_at
        step = self.record['native_forwards'][0]
        accepted = json.loads((self.folder/step['accepted']['path']).read_bytes())
        frame = lambda rank: self.folder/step['ranks'][rank]['path']
        data = json.loads(frame(1).read_bytes())
        data['prediction'] = json.loads(frame(0).read_bytes())['prediction']
        step['ranks'][1].update(sha256=self.put(frame(1),data)['sha256'])
        self.assert_gap()
        with self.assertRaisesRegex(ValueError,'输出 rank'):
            frames_at(self.folder,{'devices':['4','7']},accepted,self.record['prompt_token_ids'])

    def test_resealed_worker_still_must_match_request_prefix_rank_and_device(self):
        ref = self.record['native_forwards'][1]['ranks'][1]
        path = self.folder / ref['path']
        original = json.loads(path.read_bytes())
        edits = {'rank':0,'device':'4','forward_id':'other','trace_id':'another',
                 'internal_id':'other-engine','output_index':8,'input_ids':[0],
                 'positions':[0], 'logits_indices':[8]}
        for key,value in edits.items():
            with self.subTest(key=key):
                ref['sha256'] = self.put(path,{**original,key:value})['sha256']
                gap = self.assert_gap()[0]
                self.assertEqual((gap['subset'],gap['sample_id']), (self.case['subset'],self.case['sample_id']))

    def test_legacy_worker_annotation_does_not_change_import(self):
        ref = self.record['native_forwards'][1]['ranks'][1]
        path = self.folder/ref['path']
        frame = json.loads(path.read_bytes())
        ref['sha256'] = self.put(path, {**frame, 'evidence_kind':'synthetic'})['sha256']
        rows, issues = self.load_record()
        self.assertFalse(issues)
        self.assertNotIn('capture_gaps', next(iter(rows.values())))

    def test_one_damaged_export_does_not_hide_another_case(self):
        from token_stage.bundles import index_bundles
        second_folder = self.location/'case-1'
        shutil.copytree(self.folder,second_folder)
        valid = {**self.record, 'sample_id':1}
        second = self.put(second_folder/'record.json',valid)
        corrupt = self.put(self.folder/'record.json',self.record)
        (self.folder/self.record['raw_logits'][1]['path']).unlink()
        manifest = {'format':'token-prediction-bundle-v1','quality_report_sha256':self.sha,'evidence_kind':'synthetic',
                    'hardware':'gpu','cases':[{**self.case,'record':{**corrupt,'path':'case-0/record.json'}},
                                             {**self.case,'sample_id':1,'record':{**second,'path':'case-1/record.json'}}]}
        active = (self.case['subset'],1)
        missing = (self.case['subset'],self.case['sample_id'])
        rows,gaps = index_bundles([self.put(self.location/'cases.json',manifest)],self.sha,{active,missing})
        self.assertEqual(set(rows),{('gpu',active)})
        self.assertEqual((gaps[0]['subset'],gaps[0]['sample_id']),missing)

    def test_numerical_record_without_frames_survives_import(self):
        del self.record['native_forwards']
        self.assertFalse(self.load_record()[1])
        self.record['evidence_kind'] = 'runtime'
        self.assertFalse(self.load_record(source=False)[1])
        rows, issues = self.load_record()
        self.assertFalse(issues)
        self.assertTrue(next(iter(rows.values()))['capture_gaps'])

    def test_rank_binding_accepted_order_and_prediction_file_identity(self):
        for kind in ('missing_rank','duplicate_rank','wrong_index','foreign_vector','path_escape','bad_vector_sha','tampered_bytes'):
            with self.subTest(kind=kind):
                data = copy.deepcopy(self.record)
                step = data['native_forwards'][0]
                if kind == 'missing_rank':
                    step['ranks'].pop()
                elif kind == 'duplicate_rank':
                    step['ranks'][1] = step['ranks'][0]
                elif kind == 'wrong_index':
                    step['accepted'] = data['native_forwards'][1]['accepted']
                elif kind == 'foreign_vector':
                    data['raw_logits'][0] = data['raw_logits'][1]
                elif kind == 'path_escape':
                    step['ranks'][0]['path'] = '../case-0/'+step['ranks'][0]['path']
                elif kind == 'bad_vector_sha':
                    data['processed_probs'][0]['sha256'] = '0'*64
                else:
                    (self.folder/data['raw_logits'][0]['path']).write_bytes(bytes(6))
                if kind == 'missing_rank':
                    rows, issues = self.load_record(data)
                    self.assertFalse(issues)
                    self.assertTrue(next(iter(rows.values()))['capture_gaps'])
                else:
                    self.assert_gap(data)

    def test_missing_graph_or_peer_records_do_not_change_token_verdict(self):
        from token_stage.comparison import process_case
        key = self.case['subset'], self.case['sample_id']
        limits = {k:{'atol':0} for k in ('raw_logits','processed_scores')}
        request = {'quality_report':{'sha256':self.sha}, 'token_alignment':limits}
        for index,(mode,size) in enumerate((('FULL',1), ('FULL',2), ('PIECEWISE',1), ('PIECEWISE',2))):
            with self.subTest(mode=mode, tp=size):
                gpu = copy.deepcopy(self.record)
                gpu['graph_mode'] = mode
                gpu['gpu_engine'] = {'vllm':'0.20.2','compilation_config':{'cudagraph_mode':mode,'cudagraph_capture_sizes':[1,2]}}
                gpu['topology'] = {'tp_size':size, 'devices':gpu['topology']['devices'][:size]}
                for step in gpu['native_forwards']:
                    step['ranks'] = step['ranks'][:1]
                indexed, issues = self.load_record(gpu)
                self.assertFalse(issues)
                npu = dict(self.record)
                if size == 2:
                    npu['output_token_ids'] = [(npu['output_token_ids'][0]+1) % 3, *npu['output_token_ids'][1:]]
                indexed['npu',key] = {**self.case, 'record':self.put(self.folder/'npu.json', npu)}
                row = process_case({**self.case, 'triggers':[]}, index, indexed, self.workspace, request)
                self.assertEqual(row['result'], 'aligned' if size == 1 else 'mismatch', row)
                self.assertTrue(row['capture_gaps'])
                if size == 2:
                    self.assertEqual(row['first_anomalous_token'], 1)

    def make_graph_export(self):
        record = self.record
        record.update(evidence_kind='runtime',graph_mode='PIECEWISE',graph_forwards=[],
                      gpu_engine={'vllm':'0.20.2','compilation_config':{'cudagraph_mode':'PIECEWISE','cudagraph_capture_sizes':[1,2]}})
        for i in range(3):
            step = record['native_forwards'][max(0,i-1)]
            fid = step['forward_id'] if i else 'chunk'
            if i:
                event = self.folder/step['accepted']['path']
                step['accepted']['sha256'] = self.put(event,{**json.loads(event.read_bytes()),'forward_index':i})['sha256']
            refs = []
            for rank,source in enumerate(step['ranks']):
                path = self.folder/source['path']
                frame = json.loads(path.read_bytes())
                desc = {'num_tokens':1 if i else 2,'num_reqs':None,'uniform':False,'has_lora':False,'num_active_loras':0}
                graph = {'mode':'PIECEWISE','descriptor':desc,'replays':[
                    {'ordinal':n,'graph_id':hex((1 if i else 3)+n),'piece_index':n,'piece_count':2} for n in range(2)]}
                frame.update(graph_execution=graph,forward_index=i,forward_id=fid,evidence_kind='runtime')
                if i:
                    source['sha256'] = self.put(path,frame)['sha256']
                else:
                    frame.update(input_ids=[1,0],positions=[0,1],logits_indices=[1])
                frame.pop('prediction',None)
                frame.pop('capture_seconds',None)
                name = f'rank-{rank}/graph-{i}.json'
                refs.append({**self.put(self.folder/name,frame),'path':name})
            record['graph_forwards'].append({'forward_id':fid,'ranks':refs})

    def test_mixed_graph_round_trip_and_wrong_peer_on_an_accepted_frame(self):
        self.make_graph_export()
        config = self.record['gpu_engine']['compilation_config']
        config['cudagraph_capture_sizes'] = [2, 4]
        self.record.update(workload_mode='mixed', membership_changed=True, batch_forwards=[])
        for i, step in enumerate(self.record['graph_forwards']):
            refs = []
            for rank, source in enumerate(step['ranks']):
                path = self.folder / source['path']
                row = json.loads(path.read_bytes())
                count = len(row['positions'])
                peer = 'first-peer' if i == 0 else 'next-peer'
                row.update(count=count, batch_members=[peer, row['trace_id']], batch_row=1,
                           token_range=[1, 1+count], packed_logits_index=count, batch_num_tokens=count+1)
                row['graph_execution']['descriptor'].update(num_reqs=2, num_tokens=4 if i == 0 else 2)
                source.update(sha256=self.put(path, row)['sha256'])
                physical = f'rank-{rank}/forward-{i}.json'
                refs.append({**self.put(self.folder/physical,row), 'path':physical})
                if i:
                    frame = self.record['native_forwards'][i-1]['ranks'][rank]
                    dest = self.folder / frame['path']
                    frame['sha256'] = self.put(dest, {**json.loads(dest.read_bytes()), **row})['sha256']
            self.record['batch_forwards'].append({'forward_id':step['forward_id'], 'ranks':refs})
        rows, issues = self.load_record()
        self.assertFalse(issues)
        self.assertNotIn('capture_gaps', next(iter(rows.values())))
        ref = self.record['batch_forwards'][1]['ranks'][0]
        path = self.folder / ref['path']
        row = json.loads(path.read_bytes())
        row['batch_members'][0] = 'unexpected-peer'
        ref['sha256'] = self.put(path, row)['sha256']
        self.assert_gap()

    def test_original_graph_trace_required_including_non_output_prefill_and_all_ranks(self):
        self.make_graph_export()
        self.assertFalse(self.load_record()[1])
        for variant in ('missing','reorder','mode','shape','rank','graph','prediction','descriptor','duplicate','non-output','no-replay'):
            with self.subTest(variant=variant):
                data = copy.deepcopy(self.record)
                step = data['graph_forwards'][0]
                rank = step['ranks'][1]
                file = self.folder/rank['path']
                original = file.read_bytes()
                frame = json.loads(original)
                if variant == 'missing':
                    data.pop('graph_forwards')
                elif variant == 'reorder':
                    data['graph_forwards'].reverse()
                elif variant == 'rank':
                    step['ranks'].pop()
                elif variant == 'non-output':
                    data['graph_forwards'].pop(0)
                else:
                    graph = frame['graph_execution']
                    if variant == 'no-replay':
                        graph.pop('replays')
                    elif variant == 'mode':
                        graph['mode'] = 'NONE'
                    elif variant == 'shape':
                        graph['descriptor']['num_tokens'] = 1
                    elif variant == 'graph':
                        graph['replays'].reverse()
                    elif variant == 'prediction':
                        frame['prediction'] = {}
                    elif variant == 'descriptor':
                        graph['descriptor']['num_reqs'] = 2
                    else:
                        graph['replays'][1]['graph_id'] = graph['replays'][0]['graph_id']
                    rank['sha256'] = self.put(file,frame)['sha256']
                try:
                    if variant in ('missing', 'rank', 'non-output', 'no-replay'):
                        rows, issues = self.load_record(data)
                        self.assertFalse(issues)
                        self.assertTrue(next(iter(rows.values()))['capture_gaps'])
                    else:
                        self.assert_gap(data)
                finally:
                    file.write_bytes(original)
