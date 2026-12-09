"""验证客户成绩的单位、聚合范围与普通 NPU 成绩的双向还原。"""
from decimal import Decimal
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[4] / 'skills/vllm-model-migration'
sys.path.insert(0, str(ROOT / 'skills/vllm-precision-align/skills/vllm-precision-compare/scripts'))
from comparison.ordinary import compare


def evaluate(declared, *, metric='accuracy', unit='ratio', aggregate='mean', **part):
    spec = {'selector': {'name': metric, 'aggregation': aggregate}, 'unit': unit,
            'sample_kind': 'numeric', 'direction': 'higher'}
    scores = [{**spec, 'aggregation': aggregate, 'metric': metric, 'subset': 'math', 'count': 4,
               'samples': [], 'value': None, 'native_total': None, **part}]
    measured = {'scores': scores, 'protocol': {'dataset': 'exam', 'metrics': {metric: spec}}}
    baseline = {'dataset': 'exam', 'scores': [{'metric': metric, **declared}]}
    return compare({'baseline': baseline}, measured, {}, [])['scores'][0]


def samples(grades):
    return [{'subset': 'math', 'sample_id': i, 'score': grade} for i, grade in enumerate(grades)]


class ScoreScales(unittest.TestCase):
    def test_totals_in_both_directions_with_different_sizes(self):
        gpu = {'sample_results': samples([1, 0]), 'max_drop': 0}
        row = evaluate(gpu, native_total=0.5)
        self.assertEqual((row['precision_target'], row['gpu_sample_count'], row['npu_sample_count']), ('review_required', 2, 4))
        self.assertEqual(row['comparisons'][0]['precision_target'], 'pass')
        row = evaluate({'gpu_score': 50}, samples=samples([1, 0, 1, 0]))
        self.assertEqual((row['precision_target'], row['npu_score']), ('pass', Decimal('.5')))

    def test_scores_and_thresholds_use_their_own_units(self):
        for unit, native, limit in [('ratio', .79, .01), ('percent', 79, 1)]:
            for score in [.8, 80, '80%']:
                for drop in [limit, '1%']:
                    with self.subTest(unit=unit, score=score, drop=drop):
                        row = evaluate({'gpu_score': score, 'max_drop': drop}, unit=unit, native_total=native)
                        self.assertEqual((row['precision_target'], row['drop'], row['unit']),
                                         ('pass', Decimal('.01'), 'ratio'))
        for score, expected in [(1, 1), ('1%', Decimal('.01'))]:
            row = evaluate({'gpu_score': score}, native_total=1)
            self.assertEqual(row['gpu_score'], expected)
        row = evaluate({'gpu_score': 80, 'max_drop': 0}, metric='loss', unit='nats', native_total=80)
        self.assertEqual((row['gpu_score'], row['unit']), (80, 'nats'))

    def test_native_total_failure_and_passing_intersection(self):
        row = evaluate({'gpu_score': 1, 'max_drop': 0, 'sample_results': samples(['100%'])},
                       native_total=.5, samples=samples([1, 0]), sample_mean_verified=True)
        self.assertEqual([item['precision_target'] for item in row['comparisons']], ['fail', 'pass'])
        self.assertEqual(row['precision_target'], 'fail')

    def test_only_npu_total_matches_gpu_details_submitted_under_each_subject(self):
        spec = {'selector': {'name': 'accuracy', 'aggregation': 'mean'}, 'unit': 'ratio',
                'sample_kind': 'binary', 'direction': 'higher'}
        measured = {'protocol': {'dataset': 'exam', 'metrics': {'accuracy': spec}},
                    'scores': [{**spec, 'aggregation': 'mean', 'metric': 'accuracy', 'subset': 'all',
                                'samples': [], 'native_total': .5, 'value': None, 'count': 10}]}
        scores = [{'subset': subset, 'metric': 'accuracy', 'sample_results': [
            {'sample_id': i, 'score': grade} for i, grade in enumerate(grades)]}
            for subset, grades in [('a', [1]), ('b', [0, 1, 0])]]
        report = compare({'baseline': {'dataset': 'exam', 'scores': scores}}, measured, {}, [])
        self.assertEqual(report['conclusions']['precision_target'], 'review_required')
        row, = [r for r in report['scores'] if r['subset'] is None]
        self.assertEqual((row['gpu_score'], row['gpu_sample_count'], row['npu_sample_count']), (.5, 4, 10))
        for row in scores:
            row.pop('sample_results')
            row['gpu_score'] = .5
        report = compare({'baseline': {'dataset': 'exam', 'scores': scores}}, measured, {}, [])
        self.assertEqual(report['conclusions']['precision_target'], 'not_evaluated')

    def test_missing_denominator_preserves_common_questions(self):
        row = evaluate({'gpu_score': .5, 'sample_results': samples([1])}, samples=samples([0]),
                       count=None, sample_mean_verified=True)
        self.assertEqual(row['precision_target'], 'fail')
        self.assertEqual(row['sample_comparison']['matched'], 1)

    def test_disjoint_raw_samples_without_totals_have_no_comparison(self):
        row = evaluate({'sample_results': [{'sample_id': 'other', 'score': 1}]},
                       count=1, samples=samples([0]))
        self.assertEqual(row['precision_target'], 'not_evaluated')

    def test_raw_native_percent_is_not_interpreted_as_customer_shorthand(self):
        row = evaluate({'gpu_score': '1%', 'max_drop': 0}, unit='percent', native_total=1)
        self.assertEqual((row['gpu_score'], row['npu_score'], row['precision_target']),
                         (Decimal('.01'), Decimal('.01'), 'pass'))
        row = evaluate({'gpu_score': '100%', 'sample_results': samples(['100%'])},
                       unit='percent', native_total=100, samples=samples([100]), sample_mean_verified=True)
        self.assertEqual([c['precision_target'] for c in row['comparisons']], ['pass', 'pass'])

    def test_median_is_reconstructed_from_individual_grades_in_both_directions(self):
        for gpu, native, outcome in [
            ({'sample_results': samples([1, .5, 0])}, {'native_total': .5}, 'review_required'),
            ({'gpu_score': .5}, {'samples': samples([1, .5, 0]), 'count': 3}, 'pass')]:
            row = evaluate(gpu, aggregate='median', **native)
            self.assertEqual((row['gpu_score'], row['npu_score'], row['comparisons'][0]['precision_target']), (.5, .5, 'pass'))
            self.assertEqual(row['precision_target'], outcome)

    def test_common_mean_can_pass_despite_one_regressed_question(self):
        row = evaluate({'sample_results': samples([1, 0]), 'max_drop': 0},
                       samples=samples([0, 1]), count=4, sample_mean_verified=False)
        self.assertEqual((row['score_source'], row['precision_target']), ('matched_sample_mean', 'pass'))
        self.assertEqual(row['sample_comparison']['matched'], 2)

    def test_continuous_drop_uses_original_units_and_separate_threshold(self):
        original = {'gpu_score': .5, 'max_drop': 0, 'sample_results': samples([.5, .5])}
        measured = {'native_total': .5, 'samples': samples([.75, .25]), 'direction':'lower',
                    'count':2, 'sample_mean_verified':True}
        for limit, outcome in [(None, 'pass'), (.25, 'pass'), (.2, 'fail')]:
            policy = {} if limit is None else {'sample_policy':{'max_sample_drop':limit}}
            row = evaluate({**original, **policy}, metric='loss', unit='nats', **measured)
            agreement = row['sample_agreement']
            self.assertEqual((row['precision_target'], agreement['degraded'], agreement['improved']), (outcome, 1, 1))
            self.assertEqual(row['comparisons'][1]['aggregate_precision_target'], 'pass')
            self.assertEqual([r['diagnostic'] for r in row['sample_comparison']['items']], [outcome == 'fail'] * 2)

    def test_same_binary_correctness_passes_and_npu_only_is_not_missing(self):
        row = evaluate({'gpu_score':.5, 'sample_results':samples([0, 1])},
                       sample_kind='binary', native_total=.5, samples=samples([0, 1, 0, 1]))
        self.assertEqual(row['precision_target'], 'pass')
        self.assertEqual(row['sample_agreement']['unchanged'], 2)
        self.assertEqual(len(row['sample_comparison']['npu_only']), 2)

    def test_native_index_uses_frozen_order_and_preserves_explicit_id_types(self):
        from comparison.sample_identity import map_samples
        proof = {'dataset_sha256':'a' * 64, 'selection_sha256':'b' * 64}
        baseline = {'sample_identity':{'scheme':'native_index', 'subsets':{'语文':proof}}}
        measured = {'sample_indexes':{'语文':{**proof, 'items':[
            {'native_index':0, 'sample_id':'nested/test.jsonl#40'},
            {'native_index':1, 'sample_id':0}]}}}
        declared = {'sample_results':[{'subset':'语文', 'sample_id':i, 'score':1-i} for i in range(2)]}
        mapped, gaps = map_samples(baseline, declared, measured, ['语文'])
        self.assertEqual(gaps, [])
        self.assertEqual([row['sample_id'] for row in mapped['sample_results']], ['nested/test.jsonl#40', 0])
