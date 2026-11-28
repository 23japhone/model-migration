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
                'evidence_kind':data['evidence_kind'],'cases':[case]}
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
                 'positions':[0], 'logits_indices':[8], 'evidence_kind':'runtime'}
        for key,value in edits.items():
            with self.subTest(key=key):
                ref['sha256'] = self.put(path,{**original,key:value})['sha256']
                gap = self.assert_gap()[0]
                self.assertEqual((gap['subset'],gap['sample_id']), (self.case['subset'],self.case['sample_id']))

    def test_one_damaged_export_does_not_hide_another_case(self):
        from token_stage.bundles import index_bundles
        second_folder = self.location/'case-1'
        shutil.copytree(self.folder,second_folder)
        valid = {**self.record, 'sample_id':1}
        second = self.put(second_folder/'record.json',valid)
        corrupt = self.put(self.folder/'record.json',self.record)
        (self.folder/self.record['native_forwards'][1]['ranks'][1]['path']).unlink()
        manifest = {'format':'token-prediction-bundle-v1','quality_report_sha256':self.sha,'evidence_kind':'synthetic',
                    'hardware':'gpu','cases':[{**self.case,'record':{**corrupt,'path':'case-0/record.json'}},
                                             {**self.case,'sample_id':1,'record':{**second,'path':'case-1/record.json'}}]}
        active = (self.case['subset'],1)
        missing = (self.case['subset'],self.case['sample_id'])
        rows,gaps = index_bundles([self.put(self.location/'cases.json',manifest)],self.sha,{active,missing})
        self.assertEqual(set(rows),{('gpu',active)})
        self.assertEqual((gaps[0]['subset'],gaps[0]['sample_id']),missing)

    def test_source_bound_runtime_requires_frames_legacy_and_synthetic_still_load(self):
        del self.record['native_forwards']
        self.assertFalse(self.load_record()[1])
        self.record['evidence_kind'] = 'runtime'
        self.assertFalse(self.load_record(source=False)[1])
        self.assert_gap()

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
                self.assert_gap(data)
