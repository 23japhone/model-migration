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
        self.assertEqual((row['precision_target'], row['gpu_sample_count'], row['npu_sample_count']), ('pass', 2, 4))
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
        self.assertEqual(report['conclusions']['precision_target'], 'pass')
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
        for gpu, native in [
            ({'sample_results': samples([1, .5, 0])}, {'native_total': .5}),
            ({'gpu_score': .5}, {'samples': samples([1, .5, 0]), 'count': 3})]:
            row = evaluate(gpu, aggregate='median', **native)
            self.assertEqual((row['gpu_score'], row['npu_score'], row['precision_target']), (.5, .5, 'pass'))

    def test_common_mean_can_pass_despite_one_regressed_question(self):
        row = evaluate({'sample_results': samples([1, 0]), 'max_drop': 0},
                       samples=samples([0, 1]), count=4, sample_mean_verified=False)
        self.assertEqual((row['score_source'], row['precision_target']), ('matched_sample_mean', 'pass'))
        self.assertEqual(row['sample_comparison']['matched'], 2)
