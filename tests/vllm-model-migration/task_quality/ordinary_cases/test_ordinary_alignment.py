"""客户只比较本次普通评测的有效成绩和相同原题。"""
from decimal import Decimal
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[4] / 'skills/vllm-model-migration'
ALIGN = ROOT / 'skills/vllm-precision-align'
for folder in (ROOT / 'scripts', ALIGN / 'skills/vllm-precision-compare/scripts'):
    sys.path.insert(0, str(folder))
from customer_workflow.quality import stage
from comparison import quality


class OrdinaryAlignment(unittest.TestCase):
    def test_no_baseline_never_searches_or_scores(self):
        session = Mock()
        session.value = {'steps': {}}
        with patch('customer_workflow.quality.baseline_search.discover', side_effect=AssertionError('search')):
            stage.compare_all(session, {'accuracy': {}}, {}, {'intent': {'accuracy': True}}, Path('/unused'), Mock())
        self.assertEqual(session.value['task_quality'][0]['missing'], ['缺少客户 GPU 基线'])
        self.assertNotIn('gpu_baseline_search', session.value)

    def test_weighted_native_intersection_and_partial_verdict(self):
        from comparison.ordinary import compare
        spec = {'selector': {'name':'accuracy', 'aggregation':'mean', 'dimensions':{}}, 'unit':'ratio',
                'direction':'higher', 'sample_kind':'binary', 'sample_metric':'acc'}
        samples = lambda s, ids: [{'subset':s,'sample_id':i,'score':int(i==0)} for i in ids]
        measured = {'protocol':{'dataset':'exam', 'subsets':['a','b'], 'metrics':{'acc':spec}}, 'scores':[
            {'metric':'acc','subset':s,'count':n,'unit':'ratio','direction':'higher', 'aggregation':'mean',
             'value':Decimal(1)/n,'samples':samples(s,range(n)), 'sample_kind':'binary'}
            for s,n in [('a',1),('b',3)]]}
        baseline = {'dataset':'exam','scores':[{'metric':'acc','gpu_score':Decimal('.5'),'max_drop':0},
            {'metric':'acc','subset':'a','sample_results':[{'sample_id':0,'score':1},{'sample_id':2,'score':1}]},
            {'metric':'missing','gpu_score':1}]}
        report = compare({'baseline':baseline,'source':'reused'},measured,{},[])
        self.assertEqual(report['conclusions']['precision_target'], 'review_required')
        total, samples, missing = report['scores']
        self.assertEqual(total['npu_score'], Decimal('.5'))
        self.assertEqual(samples['sample_comparison']['matched'],1)
        self.assertEqual(samples['sample_comparison']['unmatched_count'],1)
        self.assertEqual(samples['precision_target'],'review_required')
        self.assertEqual(missing['precision_target'],'not_evaluated')

    def test_native_metric_name_wins_over_unrelated_task_alias(self):
        sys.path.insert(0, str(ALIGN / 'skills/verify-agent-plus/scripts'))
        from precision.quality.ordinary.subset import metric, native_score
        select = {'name':'accuracy','aggregation':'mean','dimensions':{}}
        f1 = {**select, 'name':'f1'}
        task = {'subset':'a','sample_ids':[0], 'metrics':{'accuracy':{'selector':f1}}}
        definition = {'identity':select, 'score':1, 'num':1,
                      'semantics':{'kind':'quality','raw_unit':'ratio','direction':'higher_is_better'},
                      'categories':[{'subsets':[{'name':'a','num':1,'score':1}]}]}
        report = {'metrics':[definition, {**definition,'identity':f1}]}
        self.assertEqual(metric(report,task,'accuracy')['identity'],select)
        _, row, paired = native_score(report, task, [('a0',{'acc':0,'accuracy':1})], 'accuracy')
        self.assertFalse(paired)
        self.assertEqual((row['native_total'],row['value'],row['samples']), (1,1,[]))

    def test_missing_aggregate_compares_common_samples_on_original_lower_scale(self):
        from comparison.ordinary import compare
        spec = {'selector':{'name':'loss','aggregation':'weighted_mean','dimensions':{}},
                'unit':'nats','direction':'lower','sample_kind':'numeric'}
        sample = {'subset':'a','sample_id':'id','score':Decimal('0.3')}
        part = {'subset':'a','metric':'loss','count':1,'samples':[sample],'value':None,'native_total':None,
                'direction':'lower','unit':'nats','aggregation':'weighted_mean','sample_kind':'numeric','selector':spec['selector']}
        measured = {'protocol':{'dataset':'x','metrics':{'loss':spec}}, 'scores':[part]}
        item = {'metric':'loss','gpu_score':1,'max_drop':Decimal('.1'),
                'sample_results':[{'subset':'a','sample_id':'id','score':Decimal('.1')}]}
        baseline = {'dataset':'x','scores':[item]}
        row = compare({'baseline':baseline},measured,{},[])['scores'][0]
        self.assertEqual((row['score_source'],row['precision_target'],row['unit']), ('individual_samples','fail','nats'))
        self.assertEqual(row['sample_comparison']['items'][0]['drop'],Decimal('.2'))
        self.assertTrue(row['reasons'])

    def test_sample_intersection_survives_incompatible_metric_outside_gpu_scope(self):
        from comparison.ordinary import compare
        spec = {'selector': {'name': 'accuracy', 'aggregation': 'mean'}, 'unit': 'ratio',
                'direction': 'higher', 'sample_kind': 'binary'}
        part = {'metric': 'accuracy', 'subset': 'b', 'value': 0, 'count': 1, 'aggregation': 'mean', **spec,
                'samples': [{'subset': 'b', 'sample_id': 7, 'score': 0}]}
        other = {**part, 'subset': 'c', 'unit': 'nats', 'samples': [{'subset': 'c', 'sample_id': 7, 'score': 0}]}
        measured = {'protocol': {'dataset': 'exam', 'metrics': {'accuracy': spec}}, 'scores': [part, other]}
        samples = {'metric': 'accuracy', 'sample_results': [{'subset': 'b', 'sample_id': 7, 'score': 1}]}
        for item in (samples, {**samples, 'gpu_score': 1}):
            baseline = {'dataset': 'exam', 'subset_list': ['a', 'b'], 'scores': [item]}
            row, = compare({'baseline': baseline}, measured, {}, [])['scores']
            self.assertEqual((row['npu_subsets'], row['precision_target']), (['b'], 'fail'))
            self.assertEqual(row['sample_comparison']['matched'], 1)
