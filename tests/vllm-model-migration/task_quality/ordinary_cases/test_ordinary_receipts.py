"""本地合成原生普通精度回执，经过实际阶段、复核和比较 CLI。"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[4] / 'skills/vllm-model-migration'
ALIGN = ROOT / 'skills/vllm-precision-align'
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ALIGN/'skills/verify-agent-plus/scripts'))
from coordination.runtime import sources
from customer_workflow import runner
from customer_workflow.quality import selection, stage
from customer_workflow.state import Session
from precision.quality.contract import run_request
from precision.inputs import canonical
from precision.runtime.evalscope.results import read_task


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    return sources.ref(path)


def lines(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row)+'\n' for row in records))
    return sources.ref(path)


def native_outputs(root, subset, grades, spec):
    snapshots, predictions, reviews, requests = [], [], [], []
    native_key = spec['selector']['name']
    sample_metric = 'acc' if native_key == 'accuracy' else native_key
    for i, grade in enumerate(grades):
        message = [{'role':'user','content':subset + str(i)}]
        answer = 'yes' if grade else 'no'
        reply = {'role':'assistant','content':answer}
        snapshots.append({'input':message,'target':'yes'})
        predictions.append({'index':i,'model':'model','messages':[*message, reply],
                'model_output':{'choices':[{'stop_reason':'stop','message': reply}]}})
        reviews.append({'index':i,'target':['yes'],'sample_score':{'sample_id':i,
                'score':{'status':'success','prediction':answer,'value':{sample_metric:grade}}}})
        pair = {f'{i}/request.bin':{'model':'model','messages':message,'max_tokens':16},
                f'{i}/response.bin':{'choices':[{'message':reply,'finish_reason':'stop'}],
                                    'usage':{'prompt_tokens':2,'completion_tokens':1,'total_tokens':3}}}
        files = {name:put(root/'http-capture'/name, data)['sha256'] for name,data in pair.items()}
        requests.append({'method':'POST','route':'/v1/chat/completions','status':200,'files':files})
    put(root/'http-capture/index.json', {'requests': requests, 'errors':[]})
    for category, rows in [('predictions',predictions),('reviews',reviews)]:
        lines(root/'evalscope'/category/'model'/f'exam_{subset}.jsonl',rows)
    stats = {'requested':len(grades),'succeeded':len(grades),'errored':0}
    score = sum(grades)/len(grades)
    native = {'identity':spec['selector'],'num':len(grades),'score':score,
              'semantics':{'kind':'quality','raw_unit':spec['unit'],'direction':'higher_is_better'},
              'categories':[{'subsets':[{'name':subset,'score':score,'num':len(grades)}]}]}
    put(root/'evalscope/reports/model/exam.json',{'schema_version':2,'dataset_name':'exam','model_name':'model',
            'metrics':[native],'execution_summary':{**stats,'incomplete':False,'subsets':{subset:stats}}})
    return put(root.parent/'samples.json',snapshots)


class OrdinaryReceiptComparison(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.spec = {'unit':'ratio','direction':'higher','selector':{'name':'accuracy','aggregation':'mean','dimensions':{}}}
        self.dep = put(self.root/'deployment.json', {'model':'model'})
        self.task = {'model':{'path':-1}, 'accuracy':{'datasets':[{'name':'exam','evaluator':'evalscope',
                'path':str(self.root/'dataset')}], 'gpu_baselines':[{'dataset':'exam','subset_list':['a','z'],'scores':[
                {'metric':'accuracy','gpu_score':0.5,'max_drop':0}, {'metric':'accuracy', 'subset':'a',
                 'sample_results':[{'sample_id':'a0','score':1},{'sample_id':'unknown','score':1}]},
                {'metric':'missing','gpu_score':1}]}]}}
        self.taskfile = self.root/'task.json'
        put(self.taskfile,self.task)
        self.work = self.root/'work'
        self.session = Session(self.work/'customer/customer-workflow', self.taskfile, self.task, 'customer', quality_requested=True)
        self.duplicate = set()
        self.refs = {'a':self.make_source('a',[1]),'b':self.make_source('b',[1,0,0])}
        self.ledger()

    def test_public_entry_reuses_old_native_scores_via_current_analyze_child(self):
        import subprocess
        handoff = put(self.root/'service-handoff.json', {'endpoint': 'http://127.0.0.1:1234',
                                                        'final_service': {'state': 'retained'}})
        deployment = put(self.root/'service.json', {'inputs': {'service': {'ownership': 'borrowed'}},
                         'evidence': {'handoff': handoff['path']}, 'detailed_report': {'handoff_sha256': handoff['sha256']}})
        original = sources.bound(self.refs['a'])
        original['inputs']['deployment'] = deployment
        original.update(success=True, uncovered=[], evidence={}, conclusions={
            'evaluation_validity': 'pass', 'comparability': 'not_evaluated', 'precision_target': 'not_evaluated'})
        source = put(Path(original['report_path']), original)
        measurement = put(self.root/'measurement.json', original['inputs'])
        stage = put(self.root/'precision.json', {'schema_version': '1.0', 'auto_diagnose': False, 'evaluations': [
            {'id': 'old', 'request': measurement, 'result': source}]})
        entry = put(self.root/'entry.json', {'schema_version': '1.0', 'scope': 'precision',
                                             'stages': {'precision': {'request': stage}}})
        cli = ROOT/'scripts/migrate.py'
        with TemporaryDirectory() as work:
            run = subprocess.run([sys.executable, '-B', str(cli), '--request', entry['path'], '--work-root',
                                  str(Path(work).resolve()), '--run-id', 'resume'], text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            full = sources.read(json.loads(run.stdout)['manifest'])
            result = sources.bound(full['stages']['precision']['receipt'])
            row = result['tasks']['evaluations']['old']
            self.assertEqual((row['mode'], row['receipt']), ('reuse', source))
            checked = sources.bound(row['revalidation'])
            self.assertNotEqual(checked['run_id'], original['run_id'])
            self.assertEqual((checked['run_id'], checked['operation'], checked['inputs']),
                             (result['run_id'], 'analyze', {'source': source}))

    def asset(self, subset, grades):
        file_row_ids = getattr(self, 'file_row_ids', False)
        file = self.root/'dataset'/subset/('test.jsonl' if file_row_ids else 'questions.jsonl')
        records = [{'question': i} for i in range(len(grades))]
        if not file_row_ids:
            for i, row in enumerate(records):
                row['id'] = subset + str(0 if subset in self.duplicate else i)
        source = lines(file, records)
        info = {'path':file.name,'size':file.stat().st_size,'sha256':source['sha256']}
        records = [{'file':file.name,'row_index':i} for i in range(len(grades))]
        asset = {'path':str(file.parent), 'format':'jsonl', 'identity':{'format':'vllm-dataset-file-list-v1',
                 'sha256':canonical([info])}, 'files':[{**info,'rows':len(grades)}],
                 'selection':{'split':'test','records':records,'count':len(records),'sha256':canonical(records)}}
        receipt = put(self.root/f'{subset}-data.json', {'task_id':'vllm-dataset-prepare','status':'completed',
                'conclusions':{'assets':'pass'},'inputs':{'source':'local','path':str(self.root/'dataset')}, 'asset':asset})
        return asset, receipt

    def make_source(self, subset, grades):
        home = self.root/'original'/subset
        root = home/'task'
        task_id = 'dataset-' + (subset if subset.isascii() else subset.encode().hex())
        original = {'dataset':task_id,'model_abbr':'model','sample_ids':list(range(len(grades))),
                    'benchmark':'exam','subset':subset,'metrics':{'acc':self.spec}}
        task = {**original,'sample_snapshot':native_outputs(root,subset,grades,self.spec),'output_root':str(root),
                'capture_required': True,'served_model':'model','max_model_len':128,'backend':'evalscope'}
        row = read_task(root,task)
        self.assertTrue(row['valid'],row['errors'])
        row['process'] = {'returncode':0}
        files = {str(root/name):digest for name,digest in row['files'].items()}
        config = put(home/'source-config.json', {'dataset_args':{'exam':{'eval_split':'test','subset_list':[subset]}},
                                                 'generation_config':{'temperature':0},'judge':{'strategy':'rule'}})
        files[config['path']] = config['sha256']
        asset, receipt = self.asset(subset, grades)
        request = {'schema_version':'1.0','dataset':receipt,'deployment':self.dep,'tasks':[original],'targets':[],
                   'evaluator':{'backend':'evalscope','python':sys.executable,'version':'1.0','config':config}}
        conditions = {'model_files':{'weight':'a'*64}, 'server_generation':{}, 'selection':asset['selection']['sha256'],
            'dataset':asset['identity'], 'evaluator_backend':'evalscope','evaluator_version':'1.0',
            'datasets':[{'benchmark':'exam','subset':subset,'evaluation_version':'1','reader_samples_sha256':'b'*64}],
            'evaluator_identity':{'configuration_sources':{'adapter':'a'*64},'packages':{'evalscope':'1.0'}}}
        file = home/'precision-manifest.json'
        return put(file,{'schema_version':'1.0','task_id':'verify-agent-plus','operation':'run','status':'completed',
                'run_id':'customer-child', 'inputs':request,'report_path':str(file),'conclusions':{'evaluation_validity':'pass'},
                'detailed_report':{'hardware':'npu','context_validation':'pass','tasks':[task],'files':files,
                    'conditions':conditions,'measurements':[row]}})

    def ledger(self, reused=False):
        requests = {'schema_version':'1.0', 'evaluations':[{'id':s} for s in self.refs]}
        rows = {s:{'status':'completed','receipt':ref, **({'mode':'reuse'} if reused else {})} for s,ref in self.refs.items()}
        session = self.session
        stage_ref = session.artifact('ordinary-stage', {'run_id':'customer-child','task_id':'vllm-precision-align',
                'operation':'run','inputs':requests, 'tasks':{'evaluations':rows}})
        entry = session.artifact('entry',{'task_id':'vllm-model-migration','run_id':'customer','stages':{
                'precision':{'receipt':stage_ref,'input_snapshot':session.artifact('requests', requests)}}})
        session.step('entry','completed',receipt=entry)
        session.value['evaluation_jobs'] = {s:{'evaluator':'evalscope','dataset':'exam','subset':s} for s in self.refs}

    def compared(self, index=0):
        row = stage.run_one(self.session, self.task['accuracy']['gpu_baselines'][0], self.work, index)
        self.assertEqual(row.get('status'),'completed',row)
        report = sources.bound(row['quality_report'])
        self.assertEqual(row['formal_requests'], 0)
        return report

    def test_native_projection_and_weighted_intersection_through_public_children(self):
        report = self.compared()
        self.assertEqual(report['conclusions']['precision_target'], 'review_required', report['conclusions'])
        self.assertEqual(report['scores'][0]['precision_target'], 'pass')
        total, paired, missing = report['scores']
        self.assertAlmostEqual(total['npu_score'], .5)
        self.assertEqual(total['score_source'], 'weighted_native_mean')
        self.assertEqual(paired['sample_comparison']['items'][0]['sample_id'],'a0')
        self.assertEqual(paired['sample_comparison']['unmatched_count'],1)
        self.assertEqual(missing['precision_target'],'not_evaluated')
        self.assertTrue(any('仅有 NPU 子集分' in s and 'b/' in s for s in report['uncovered']))
        self.assertTrue(any('总分范围不同' in s for s in report['uncovered']))
        evidence = report['evidence']
        self.assertEqual(evidence['ordinary_sources'],self.refs)
        checked = sources.bound(evidence['verification'])
        self.assertEqual(checked['detailed_report']['formal_requests'],0)
        self.assertEqual(set(checked['detailed_report']['native_requests']), {'a','b'})
        for native in checked['detailed_report']['native_requests'].values():
            self.assertEqual(run_request(native), native)

    def test_ratio_and_percent_receipts_share_units_and_matched_samples(self):
        self.spec = {**self.spec, 'unit': 'percent'}
        self.refs['b'] = self.make_source('b', [0, 100, 0])
        self.ledger()
        base = self.task['accuracy']['gpu_baselines'][0]
        base['subset_list'] = ['a', 'b']
        base['scores'] = [{'metric': 'accuracy', 'gpu_score': '50%', 'max_drop': .01,
                           'sample_results': [{'subset': s, 'sample_id': s + '0', 'score': 1} for s in ['a', 'b']]}]
        row, = self.compared()['scores']
        self.assertEqual([c['precision_target'] for c in row['comparisons']], ['pass', 'fail'])
        self.assertEqual(row['comparisons'][0]['npu_score'], .5)
        self.assertEqual(row['comparisons'][0]['target']['max_drop'], .01)
        self.assertEqual(row['sample_comparison']['matched'], 2)

    def test_explicit_native_indexes_require_same_frozen_selection_and_dataset(self):
        from customer_workflow.quality.inputs import normalize_baseline
        self.file_row_ids = True
        self.spec = {**self.spec, 'selector': {**self.spec['selector'], 'name': 'exact_match'}}
        self.refs = {name: self.make_source(name, [0, 1]) for name in ('数学', '常识')}
        self.ledger()
        proof = {}
        samples = []
        for subset, source in self.refs.items():
            asset = sources.bound(sources.bound(source)['inputs']['dataset'])['asset']
            proof[subset] = {'dataset_sha256': asset['identity']['sha256'],
                             'selection_sha256': asset['selection']['sha256']}
            samples.extend({'subset': subset, 'sample_id': i, 'score': 1-i} for i in range(2))
        base = {'dataset': 'exam', 'subset_list': list(proof), 'scores': [
            {'metric': 'exact_match', 'gpu_score': .5, 'sample_results': samples}]}
        mismatch = {name: {**value, 'selection_sha256':'0' * 64} for name, value in proof.items()}
        for index, (schemes, expected_count) in enumerate(((None, 0), (proof, 4), (mismatch, 0))):
            with self.subTest(expected_count=expected_count):
                declaration = dict(base)
                if schemes:
                    declaration['sample_identity'] = {'scheme': 'native_index', 'subsets': schemes}
                self.task['accuracy']['gpu_baselines'] = [normalize_baseline(declaration)]
                row, = self.compared(index)['scores']
                self.assertEqual(row['sample_comparison']['matched'], expected_count)
                self.assertEqual(row['precision_target'], 'review_required')
                if expected_count:
                    agreement = row['sample_agreement']
                    self.assertEqual((agreement['correct_to_wrong'], agreement['wrong_to_correct']), (2, 2))
                    self.assertEqual({(p['subset'], p['sample_id']) for p in row['sample_comparison']['items']},
                                     {(s, f'test.jsonl#{i}') for s in proof for i in range(2)})

    def test_duplicate_stable_ids_keep_the_native_mean_and_exclude_roster(self):
        self.duplicate.add('b')
        self.refs['b'] = self.make_source('b', [1,0,0])
        self.ledger()
        report = self.compared()
        self.assertEqual(report['conclusions']['precision_target'], 'review_required', report['conclusions'])
        self.assertEqual(report['scores'][0]['precision_target'], 'pass')
        self.assertEqual(report['scores'][0]['npu_score'], .5)
        checked = sources.bound(report['evidence']['verification'])
        self.assertEqual(checked['detailed_report']['stable_samples']['b'], [])
        self.assertTrue(any('逐题身份无法核对' in s for s in report['uncovered']))

    def test_gpu_detail_against_npu_total_without_pairable_ids(self):
        self.duplicate.add('b')
        self.refs = {'b': self.make_source('b', [0, 1, 0, 1])}
        self.ledger()
        base = self.task['accuracy']['gpu_baselines'][0]
        base.pop('subset_list')
        base['scores'] = [{'metric': 'accuracy', 'sample_results': [
            {'subset': 'b', 'sample_id': 'gpu1', 'score': '100%'},
            {'subset': 'b', 'sample_id': 'gpu2', 'score': 0}]}]
        row, = self.compared()['scores']
        self.assertEqual((row['precision_target'], row['gpu_score'], row['npu_score']), ('review_required', .5, .5))
        self.assertEqual([r['precision_target'] for r in row['comparisons']], ['pass', 'not_evaluated'])
        self.assertEqual((row['gpu_sample_count'], row['npu_sample_count']), (2, 4))
        self.assertEqual(row['sample_comparison']['matched'], 0)

    def test_explicit_gpu_total_uses_matching_native_scopes_when_available(self):
        self.refs['c'] = self.make_source('c', [0,0,0,0])
        self.ledger()
        self.task['accuracy']['gpu_baselines'][0]['subset_list'] = ['a','b']
        row = self.compared()['scores'][0]
        self.assertEqual((row['precision_target'], row['npu_score'], row['npu_subsets']), ('pass',.5,['a','b']))

    def test_invalidated_environment_refuses_old_ordinary_receipts(self):
        self.session.value['evalscope_environment'] = {'invalidated':True}
        observed, gaps = selection.candidates(self.session,'exam')
        self.assertEqual(observed,{})
        self.assertTrue(any('环境未就绪' in g for g in gaps))


    def test_changed_sibling_preserves_only_valid_current_ordinary_receipt(self):
        path = self.root/'original/b/task/evalscope/reviews/model/exam_b.jsonl'
        path.write_text(path.read_text()+'\n')
        report = self.compared()
        self.assertEqual(report['conclusions']['precision_target'], 'review_required', report['conclusions'])
        self.assertEqual(report['scores'][0]['precision_target'], 'pass')
        self.assertEqual(report['evidence']['ordinary_sources'], {'a':self.refs['a']})
        self.assertTrue(any('b：' in s for s in report['uncovered']))

    def test_foreign_candidate_rejected_and_previous_current_receipt_reusable(self):
        self.ledger(reused=True)
        observed, gaps = selection.candidates(self.session, 'exam')
        self.assertEqual(observed,{})
        self.assertEqual(len(gaps),2)
        self.ledger()
        original = self.session.value.copy()
        self.session = Session(self.work/'customer/customer-workflow',self.taskfile,self.task,'customer',quality_requested=True)
        self.session.previous = original
        self.ledger(reused=True)
        self.assertEqual(selection.candidates(self.session,'exam'), (self.refs,[]))
