import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
from pathlib import Path
import tempfile
import unittest

from analysis.dimension_interventions import analyze_scores as analysis


def row(key, value, run='run1', status='completed'):
    return dict(model='test', question_id=key, data=dict(model_id='test', run_id=run,
        status=status, finish_reason='stop', liwc=dict(status='completed', dictionary='LIWC22', scores={'we': value})))


class AnalysisTests(unittest.TestCase):
    def test_sample_sd_and_normal_interval(self):
        stats = analysis.confidence([1, 2, 3])
        self.assertEqual(stats['sd'], 1)
        self.assertAlmostEqual(stats['ci_upper'], 2 + 1.96 / math.sqrt(3))
        self.assertIsNone(analysis.confidence([])['mean'])
        self.assertIsNone(analysis.confidence([2])['ci_error'])

    def test_pairing_and_target_only_scores(self):
        manifest = dict(models=['test'], run_id='enhanced', conditions={'we': {}})
        snapshots = dict(baseline=[row('a', 1), row('b', 3), row('c', 99)],
                         we=[row('b', 5, 'enhanced'), row('a', 3, 'enhanced'), row('c', 100, 'enhanced', 'failed')])
        summaries, pairs = analysis.summarize(snapshots, manifest, 'run1')
        stats = summaries[0]
        self.assertEqual(stats['baseline']['mean'], 2)
        self.assertEqual(stats['enhanced']['mean'], 4)
        self.assertEqual(stats['difference']['mean'], 2)
        self.assertEqual(stats['difference']['ci_error'], 0)
        self.assertEqual(stats['baseline_unmatched'], 1)
        self.assertEqual(len(pairs), 2)
        with tempfile.TemporaryDirectory() as folder:
            analysis.write_tables(Path(folder), summaries, pairs)
            self.assertTrue((Path(folder) / 'summary.csv').exists())


if __name__ == '__main__':
    unittest.main()
