import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tilt import score_batches as pipeline


class LiwcTests(unittest.TestCase):
    def test_collect_selected_model_skips_retired_model_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            ids = Path(temp) / 'ids.json'
            model = 'gpt-4.1-2025-04-14'
            ids.write_text(json.dumps({model: 'new-batch', 'gpt-4.5-preview': 'failed-batch'}))
            with patch.object(pipeline.retrieve, 'BATCH_IDS_FILE', ids), \
                    patch.object(pipeline.retrieve, 'load_input_questions', return_value={'q': 'Prompt'}) as load, \
                    patch.object(pipeline.retrieve, 'create_client'), \
                    patch.object(pipeline.retrieve, 'fetch_results', return_value=('validating', False, [], None)) as fetch, \
                    patch.object(pipeline.retrieve, 'connect_firestore') as connect, \
                    patch.object(pipeline, 'CACHE_DIR', Path(temp)):
                pipeline.main(models=[model])
                load.assert_called_once_with(model)
                self.assertEqual(fetch.call_args.args[2], 'new-batch')
                connect.assert_not_called()

    def test_full_score_upload_preserves_all_dimensions(self):
        with tempfile.TemporaryDirectory() as temp:
            scores = {key: 1.25 for key in pipeline.FIREBASE_LIWC_CATEGORIES}
            scores.update(WC=100, Tone=99, article=4)
            data = {'response': 'Answer', 'liwc': {
                'status': 'completed', 'dictionary': 'LIWC22', 'scores': scores}}
            db = MagicMock()
            checkpoint = Path(temp) / 'checkpoint.json'
            args = (db, 'new_dataset', 'run1', 'model', {'q': data}, {}, checkpoint)
            self.assertEqual(pipeline.upload(*args, all_scores=True), 1)
            self.assertEqual(db.batch.return_value.set.call_args.args[1]['liwc']['scores'], scores)
            self.assertEqual(pipeline.upload(*args, all_scores=True), 0)
            scores['Tone'] = float('nan')
            with self.assertRaisesRegex(ValueError, 'Invalid LIWC'):
                pipeline.firebase_payload(data, all_scores=True)

    def test_resolve_liwc_folder_and_app_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            app = Path(temp) / 'LIWC-22.app'
            folder = app / 'Contents' / 'MacOS'
            folder.mkdir(parents=True)
            executable = folder / 'LIWC-22-cli'
            executable.write_text('#!/bin/sh\n')
            executable.chmod(0o755)
            for value in (app, folder, executable):
                self.assertEqual(pipeline.resolve_liwc_executable(str(value)), str(executable.resolve()))
            with self.assertRaisesRegex(ValueError, 'No executable LIWC-22-cli'):
                pipeline.resolve_liwc_executable(temp)
        self.assertEqual(pipeline.resolve_liwc_executable('LIWC-22-cli'), 'LIWC-22-cli')

    def results(self):
        return {'q1': {'response': 'Hello,\n"world" — yes!', 'status': 'completed'},
                'q2': {'response': 'Second answer', 'status': 'completed'},
                'q3': {'response': None, 'status': 'failed'}}

    def fake_cli(self, rows):
        def run(command, **kwargs):
            Path(command[command.index('--output') + 1]).write_text(
                '\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
        return run

    def test_scores_join_by_id_even_when_output_reordered(self):
        with tempfile.TemporaryDirectory() as temp:
            rows = [{'Row ID': 'r00000001', 'Segment': 1, 'WC': 2},
                    {'Row ID': 'r00000000', 'Segment': 1, 'WC': 4}]
            with patch.object(pipeline.subprocess, 'run', side_effect=self.fake_cli(rows)):
                result = pipeline.score(self.results(), Path(temp), 'liwc', 'LIWC22')
            self.assertEqual(result['q1']['liwc']['scores']['WC'], 4)
            self.assertEqual(result['q2']['liwc']['scores']['WC'], 2)
            self.assertEqual(result['q3']['liwc']['status'], 'skipped')
            import csv
            with (Path(temp) / 'liwc_input.csv').open(newline='') as stream:
                self.assertEqual(list(csv.reader(stream))[1][1], self.results()['q1']['response'])

    def test_license_failure_has_actionable_message(self):
        def fail(command, **kwargs):
            kwargs['stdout'].write('Unable to connect to LIWC-22 license server.')
            raise pipeline.subprocess.CalledProcessError(1, command)
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(pipeline.subprocess, 'run', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'Open the LIWC-22 desktop app'):
                    pipeline.score(self.results(), Path(temp), 'liwc', 'LIWC22')
            self.assertIn('license server', (Path(temp) / 'liwc_cli.log').read_text())

    def test_bad_output_rejected(self):
        valid = {'Row ID': 'r00000000', 'Segment': 1, 'WC': 4}
        for rows in ([valid], [valid, valid], [dict(valid, Segment=2)],
                     [dict(valid, WC='not numeric')], [dict(valid, **{'Row ID': 'unknown'})]):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as temp:
                with patch.object(pipeline.subprocess, 'run', side_effect=self.fake_cli(rows)):
                    with self.assertRaises(ValueError):
                        pipeline.score(self.results(), Path(temp), 'liwc', 'LIWC22')

    def test_upload_no_reads_and_repeat_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            db = MagicMock()
            checkpoint = Path(temp) / 'checkpoint.json'
            results = self.results()
            args = (db, 'dataset', 'run1', 'model', results, {}, checkpoint)
            self.assertEqual(pipeline.upload(*args), 3)
            self.assertEqual(pipeline.upload(*args), 0)
            self.assertEqual(db.batch.return_value.set.call_count, 3)
            db.batch.return_value.commit.assert_called_once()
            self.assertFalse(any(call[0].endswith('.get') for call in db.mock_calls))
            results['q1']['liwc'] = {'scores': {'WC': 4}}
            self.assertEqual(pipeline.upload(*args), 1)

    def test_upload_filters_cached_scores_and_replaces_liwc_map(self):
        with tempfile.TemporaryDirectory() as temp:
            db = MagicMock()
            scores = {key: 1.25 for key in pipeline.FIREBASE_LIWC_CATEGORIES}
            scores.update(WC=100, Tone=99)
            data = {'response': 'Answer', 'liwc': {
                'status': 'completed', 'dictionary': 'LIWC22', 'scores': scores}}
            checkpoint = Path(temp) / 'checkpoint.json'
            # Simulate a previous full-score upload; the smaller payload must be written once.
            pipeline.save_json(checkpoint, {'responses': {'q': pipeline.digest(data)}, 'questions': {}})
            args = (db, 'dataset', 'run', 'model', {'q': data}, {}, checkpoint)
            self.assertEqual(pipeline.upload(*args), 1)
            call = db.batch.return_value.set.call_args
            self.assertEqual(set(call.args[1]['liwc']['scores']), set(pipeline.FIREBASE_LIWC_CATEGORIES))
            self.assertIn('liwc', call.kwargs['merge'])
            self.assertIn('WC', data['liwc']['scores'])
            self.assertEqual(pipeline.upload(*args), 0)
            del scores['prosocial']
            db.reset_mock()
            with self.assertRaises(ValueError):
                pipeline.upload(*args)
            db.batch.assert_not_called()

    def test_commit_failure_does_not_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            db = MagicMock()
            db.batch.return_value.commit.side_effect = RuntimeError('offline')
            checkpoint = Path(temp) / 'checkpoint.json'
            with self.assertRaises(RuntimeError):
                pipeline.upload(db, 'dataset', 'run', 'model', self.results(), {}, checkpoint)
            self.assertFalse(checkpoint.exists())

    def test_missing_results_and_unknown_ids(self):
        result = pipeline.normalize('openai', 'expired', [], None, {'q': 'prompt'}, 'model', 'batch', 'run')
        self.assertEqual(result['q']['status'], 'failed')
        with self.assertRaises(ValueError):
            pipeline.normalize('openai', 'completed', [{'custom_id': 'unknown', 'error': {'code': 'x'}}],
                               None, {'q': 'prompt'}, 'model', 'batch', 'run')

    def test_scoring_failure_never_connects_firestore(self):
        with tempfile.TemporaryDirectory() as temp:
            ids = Path(temp) / 'ids.json'
            ids.write_text('{"gpt-4": "batch"}')
            row = {'custom_id': 'q', 'response': {'status_code': 200,
                   'body': {'choices': [{'message': {'content': 'Answer'}}]}}}
            with patch.object(pipeline.retrieve, 'BATCH_IDS_FILE', ids), \
                 patch.object(pipeline.retrieve, 'load_input_questions', return_value={'q': 'Prompt'}), \
                 patch.object(pipeline.retrieve, 'create_client'), \
                 patch.object(pipeline.retrieve, 'fetch_results', return_value=('completed', True, [row], None)), \
                 patch.object(pipeline, 'score', side_effect=RuntimeError('LIWC unavailable')), \
                 patch.object(pipeline.retrieve, 'connect_firestore') as connect, \
                 patch.object(pipeline, 'UPLOAD', True), \
                 patch.object(pipeline, 'CACHE_DIR', Path(temp)):
                with self.assertRaises(SystemExit):
                    pipeline.main()
                connect.assert_not_called()
                self.assertEqual(len(list(Path(temp).rglob('provider_results.json'))), 1)

if __name__ == '__main__':
    unittest.main()
