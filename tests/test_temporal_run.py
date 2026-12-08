import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_calling import gpt_batches as experiment


class TemporalRunTests(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        questions = Path(directory.name) / 'prompts.json'
        questions.write_text(json.dumps([
            {'id': f'q{i:03d}', 'query': f'Test prompt {i}'} for i in range(300)
        ]))
        override = patch.object(experiment, 'QUESTION_FILE', questions)
        override.start()
        self.addCleanup(override.stop)
    def test_replacement_preserves_original_and_submits_only_new_model(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(experiment.io, 'BATCH_ROOT', Path(temp) / 'batches'), \
                patch.object(experiment.sender, 'CLAUDE_MAX_TOKENS', 4096), \
                patch.object(experiment.sender, 'DATASET', 'original'):
            old_models = [experiment.REPLACED_MODEL if m == experiment.REPLACEMENT_MODEL else m
                          for m in experiment.MODELS]
            with patch.object(experiment, 'MODELS', old_models):
                experiment.main('prepare')
            root = Path(temp) / 'batches' / 'temporal' / experiment.COLLECTION
            before = json.loads((root / 'manifest.json').read_text())
            ids_path = root / f'batch_ids_{experiment.COLLECTION}.json'
            original_ids = {m: f'existing-{m}' for m in old_models}
            ids_path.write_text(json.dumps(original_ids))
            experiment.main('prepare')
            after = json.loads((root / 'manifest.json').read_text())
            self.assertEqual(json.loads((root / 'manifest_before_gpt41.json').read_text()), before)
            self.assertNotIn(experiment.REPLACED_MODEL, after['models'])
            self.assertNotIn(experiment.REPLACED_MODEL, after['requests'])
            for model in set(old_models) - {experiment.REPLACED_MODEL}:
                self.assertEqual(before['requests'][model], after['requests'][model])
            self.assertEqual(json.loads(ids_path.read_text()), original_ids)
            body = after['requests'][experiment.REPLACEMENT_MODEL][0]['body']
            self.assertEqual(body['model'], 'gpt-4.1-2025-04-14')
            self.assertEqual(body['temperature'], 0)
            self.assertEqual(body['top_p'], 1)
            self.assertNotIn('reasoning_effort', body)
            def fake_submit(client, model, filename, ids, path):
                ids[model] = 'new-gpt41-batch'
                Path(path).write_text(json.dumps(ids))
            with patch.object(experiment.sender, 'create_client') as create, \
                    patch.object(experiment.sender, 'submit_batch', side_effect=fake_submit) as submit:
                experiment.main('submit', [experiment.REPLACEMENT_MODEL])
                create.assert_called_once_with('openai')
                submit.assert_called_once()
                self.assertEqual(submit.call_args.args[1], experiment.REPLACEMENT_MODEL)
                experiment.main('submit', [experiment.REPLACEMENT_MODEL])
                self.assertEqual(submit.call_count, 1)
            self.assertEqual(json.loads(ids_path.read_text()),
                             {**original_ids, experiment.REPLACEMENT_MODEL: 'new-gpt41-batch'})

    def test_collection_can_target_replacement_only(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(experiment.io, 'BATCH_ROOT', Path(temp) / 'batches'), \
                patch.object(experiment.sender, 'CLAUDE_MAX_TOKENS', 4096), \
                patch.object(experiment.io, 'DATASET'), patch.object(experiment.io, 'BATCH_DIR'), \
                patch.object(experiment.io, 'BATCH_IDS_FILE'), \
                patch.object(experiment.scoring, 'COLLECTION_NAME'), \
                patch.object(experiment.scoring, 'RUN_ID'), patch.object(experiment.scoring, 'UPLOAD'), \
                patch.object(experiment.scoring, 'WRITE_QUESTIONS'), \
                patch.object(experiment.scoring, 'UPLOAD_ALL_LIWC'):
            experiment.main('prepare')
            with patch.object(experiment.scoring, 'main') as collect:
                experiment.main('collect', [experiment.REPLACEMENT_MODEL])
                collect.assert_called_once_with(models=[experiment.REPLACEMENT_MODEL])
                self.assertTrue(experiment.scoring.UPLOAD_ALL_LIWC)

    def test_frozen_requests_and_saved_ids_prevent_resubmission(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(experiment.io, 'BATCH_ROOT', Path(temp) / 'batches'), \
                patch.object(experiment.sender, 'CLAUDE_MAX_TOKENS', 4096), \
                patch.object(experiment.sender, 'DATASET', 'original'):
            experiment.main('prepare')
            root = Path(temp) / 'batches' / 'temporal' / experiment.COLLECTION
            manifest = json.loads((root / 'manifest.json').read_text())
            self.assertEqual(len(manifest['models']), 10)
            self.assertTrue(all(len(rows) == 300 for rows in manifest['requests'].values()))
            self.assertEqual(manifest['requests']['claude-opus-5-5'][0]['params']['max_tokens'], 32768)
            ids_path = root / f'batch_ids_{experiment.COLLECTION}.json'
            ids_path.write_text(json.dumps({m: f'existing-{m}' for m in experiment.MODELS}))
            with patch.object(experiment.sender, 'create_client') as client, \
                    patch.object(experiment.sender, 'submit_batch') as submit:
                experiment.main('submit')
                client.assert_not_called()
                submit.assert_not_called()
            request = root / f'batch_{experiment.COLLECTION}_gpt-4.jsonl'
            request.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Frozen request file changed'):
                experiment.main('prepare')

    def test_interrupted_submission_refuses_paid_retry(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(experiment.io, 'BATCH_ROOT', Path(temp) / 'batches'), \
                patch.object(experiment.sender, 'CLAUDE_MAX_TOKENS', 4096), \
                patch.object(experiment.sender, 'DATASET', 'original'):
            experiment.main('prepare')
            root = Path(temp) / 'batches' / 'temporal' / experiment.COLLECTION
            (root / f'{experiment.MODELS[0]}.submission_pending').write_text('pending')
            with patch.object(experiment.sender, 'create_client'), \
                    patch.object(experiment.sender, 'submit_batch') as submit:
                with self.assertRaisesRegex(RuntimeError, 'Interrupted submission'):
                    experiment.main('submit')
                submit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
