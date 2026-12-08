import copy
from itertools import permutations, product
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.stats import permutation_test, t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.gpt_models import analyze_scores as analysis


class TemporalAnalysisTests(unittest.TestCase):
    def test_amended_analysis_waits_for_replacement_scores(self):
        model = 'gpt-4.1-2025-04-14'
        manifest = {'amendments': [{'replacement_model': model}]}
        with self.assertRaisesRegex(ValueError, 'not collected/scored yet'):
            analysis.require_replacement_scores({model: {}}, manifest)
        analysis.require_replacement_scores({model: {'q': {'WC': 30}}}, manifest)

    def test_paired_exact_matches_scipy_and_zero_difference_is_nonsignificant(self):
        differences = np.array([[1., 0.], [2., 0.], [4., 0.], [-1., 0.]])
        effect, p = analysis.paired_permutation(differences, 100, np.random.default_rng(1))
        reference = permutation_test((differences[:, 0],), lambda x: abs(x.mean()),
                                     permutation_type='samples', alternative='greater', n_resamples=np.inf)
        self.assertAlmostEqual(p[0], reference.pvalue)
        self.assertEqual(p[1], 1)
        self.assertAlmostEqual(effect[0], 1.5)

    def test_omnibus_matches_exhaustive_paired_label_assignments(self):
        cube = np.array([[[1.], [3.], [4.]], [[2.], [5.], [6.]], [[5.], [6.], [9.]]])
        observed, p, effect, metadata = analysis.omnibus_permutation(cube, 999, np.random.default_rng(1))
        def statistic(values):
            centered = values - values.mean(axis=1, keepdims=True)
            return len(values) * np.sum(centered.mean(axis=0) ** 2)
        assignments = list(permutations(range(3)))
        null = [statistic(np.array([cube[i, order, :] for i, order in enumerate(orders)]))
                for orders in product(assignments, repeat=3)]
        self.assertAlmostEqual(observed[0], statistic(cube))
        self.assertAlmostEqual(p[0], np.mean(np.array(null) >= observed[0] - 1e-12))
        self.assertTrue(metadata['exact'])
        self.assertEqual(metadata['permutations'], 216)
        self.assertGreater(effect[0], 0)
        constant = np.ones((3, 3, 2))
        _, p, effect, _ = analysis.omnibus_permutation(constant, 999, np.random.default_rng(1))
        np.testing.assert_array_equal(p, 1)
        np.testing.assert_array_equal(effect, 0)

    def test_generation_regression_matches_explicit_dummy_ols_and_cluster_sandwich(self):
        rng = np.random.default_rng(42)
        n, k = 12, 8
        cube = rng.normal(size=(n, k, 3)) + np.arange(n)[:, None, None] * 10
        cube += np.arange(1, k + 1)[None, :, None] * np.array([.3, -.3, 0.])
        x = np.column_stack((np.repeat(np.eye(n), k, axis=0), np.tile(np.arange(1, k+1), n)))
        bread = np.linalg.inv(x.T @ x)
        result = analysis.generation_regression(cube)
        for j in range(3):
            y = cube[:, :, j].ravel()
            coef = np.linalg.lstsq(x, y, rcond=None)[0]
            residual = y - x @ coef
            scores = (x * residual[:, None]).reshape(n, k, n+1).sum(axis=1)
            covariance = bread @ (scores.T @ scores) @ bread
            covariance *= n/(n-1) * (n*k-1)/(n*k-(n+1))
            se = np.sqrt(covariance[-1, -1])
            self.assertAlmostEqual(result[0][j], coef[-1])
            self.assertAlmostEqual(result[1][j], se)
            self.assertAlmostEqual(result[3][j], student_t.sf(coef[-1]/se, n-1))
        shifted = analysis.generation_regression(cube + rng.normal(size=(n, 1, 3))*100)
        for a, b in zip(result, shifted):
            np.testing.assert_allclose(a, b, atol=1e-11)

    def test_generation_regression_direction_constants_and_magnitudes(self):
        x = np.arange(1, 9)
        cube = np.stack([np.column_stack((x, -x, x*0+7, x*3)) + b for b in (0., 10., 20.)])
        beta, se, statistic, p, low, high = analysis.generation_regression(cube)
        np.testing.assert_allclose(beta, [1, -1, 0, 3])
        np.testing.assert_allclose(p, [0, 1, 1, 0])
        np.testing.assert_allclose(se, 0)
        with self.assertRaises(ValueError):
            analysis.generation_regression(cube[:1])

    def test_trend_ignores_calendar_spacing_and_exports_regression_statistics(self):
        models = ['a', 'b', 'c', 'd']
        cube = np.array([[[i + baseline] for i in (1., 2., 4., 9.)] for baseline in (0., 10., 20.)])
        first, boot, metadata = analysis.trend_analysis(cube, models, ['we'],
            {m: {'date': d} for m, d in zip(models, ('2020-01-01', '2020-02-01', '2022-01-01', '2026-01-01'))},
            100, 1, .05)
        second, _, _ = analysis.trend_analysis(cube, models, ['we'], {}, 100, 1, .05)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first[0]['slope_per_generation'], 2.6)
        self.assertTrue(first[0]['significant'])
        self.assertNotIn('spearman_rho', first[0])
        self.assertFalse(metadata['calendar_spacing_used'])
        self.assertEqual(metadata['alternative'], 'greater')
        self.assertEqual(metadata['generation_positions'], [1, 2, 3, 4])
        self.assertEqual(metadata['df_inference'], 2)
        self.assertEqual(boot.shape, (100, 4, 1))

    def test_excluded_model_cannot_affect_fields_or_matching(self):
        manifest = {'models': ['a', 'gpt-4.1-2025-04-14'], 'run_id': 'run1',
                    'questions': [{'id': 'q'}],
                    'amendments': [{'replacement_model': 'gpt-4.1-2025-04-14'}]}
        def row(model, scores):
            return {'model': model, 'question_id': 'q', 'data': {
                'model_id': model, 'run_id': 'run1', 'status': 'completed', 'finish_reason': 'stop',
                'liwc': {'status': 'completed', 'dictionary': 'LIWC22', 'scores': scores}}}
        rows = [row('a', {'we': 1}), row('gpt-4.1-2025-04-14', {'excluded_only': 9})]
        active_rows, active_manifest = analysis.analysis_inputs(rows, manifest, {'gpt-4.1-2025-04-14': 'test exclusion'})
        valid, categories, _ = analysis.eligible(active_rows, active_manifest)
        self.assertEqual(active_manifest['models'], ['a'])
        self.assertEqual(active_manifest['amendments'], [])
        self.assertEqual(categories, ['we'])
        self.assertEqual(list(valid), ['a'])
        self.assertEqual(len(manifest['models']), 2)  # Frozen source remains intact.
        analysis.require_replacement_scores(valid, active_manifest)

    def test_eligibility_preserves_counts_and_excludes_failures_filters_truncation(self):
        models = ['gpt-4', 'gpt-4o', 'gpt-4.5-preview']
        manifest = {'models': models, 'run_id': 'run1',
                    'questions': [{'id': f'q{i}'} for i in range(5)]}
        def row(model, question):
            return {'model': model, 'question_id': question, 'data': {
                'model_id': model, 'run_id': 'run1', 'status': 'completed', 'finish_reason': 'stop',
                'liwc': {'status': 'completed', 'dictionary': 'LIWC22', 'scores': {'WC': 250., 'we': 1.}}}}
        rows = [row(m, f'q{i}') for m in models for i in range(5)]
        rows[0]['data']['finish_reason'] = 'content_filter'
        rows[1]['data']['finish_reason'] = 'length'
        rows[2]['data']['liwc']['scores']['we'] = float('nan')
        for r in rows[10:]:
            r['data']['status'] = 'failed'
            r['data']['liwc'] = {'status': 'skipped', 'scores': None}
        valid, columns, exclusions = analysis.eligible(rows, manifest)
        self.assertEqual(len(valid['gpt-4']), 2)
        self.assertEqual(len(valid['gpt-4.5-preview']), 0)
        self.assertEqual(valid['gpt-4']['q3']['WC'], 250)
        self.assertEqual({r['reason'] for r in exclusions['gpt-4']},
                         {'filtered_response', 'truncated', 'invalid_or_missing_scores'})
        cube, ids = analysis.matched_cube(valid, models[:2], columns)
        self.assertEqual(ids, ['q3', 'q4'])
        self.assertEqual(cube.shape, (2, 2, 2))
        self.assertEqual(analysis.unit('WC'), 'words')
        self.assertEqual(analysis.unit('Tone'), 'index points')

    def test_pairwise_fdr_is_over_all_pairs_and_dimensions(self):
        cube = np.array([[[i, 4.], [i + 2, 4.], [i + 4, 4.]] for i in range(10)], dtype=float)
        omnibus, pairs, boot, _ = analysis.frontier_analysis(cube, ['a', 'b', 'c'], ['we', 'Tone'],
                                                            999, 200, 12, .05)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(len(omnibus), 2)
        self.assertEqual(omnibus[1]['q_value'], 1)
        for r in pairs:
            if r['dimension'] == 'Tone':
                self.assertFalse(r['significant'])
            else:
                self.assertAlmostEqual(r['ci95_low'], r['mean_difference_a_minus_b'])
                self.assertAlmostEqual(r['ci95_high'], r['mean_difference_a_minus_b'])
                self.assertIsNone(r['paired_cohen_dz'])  # Undefined when paired variance is zero.

    def test_duplicate_rows_are_rejected(self):
        manifest = {'models': ['a'], 'run_id': 'run1', 'questions': [{'id': 'q'}]}
        row = {'model': 'a', 'question_id': 'q', 'data': {'model_id': 'a', 'run_id': 'run1',
               'status': 'completed', 'liwc': {'status': 'completed', 'dictionary': 'LIWC22', 'scores': {'we': 1.}}}}
        with self.assertRaisesRegex(ValueError, 'duplicate response'):
            analysis.eligible([row, copy.deepcopy(row)], manifest)


if __name__ == '__main__':
    unittest.main()
