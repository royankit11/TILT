import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model_calling import dimension_batches as experiment


class DimensionTests(unittest.TestCase):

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
    def test_all_conditions_preserve_ids_and_prepend_instruction(self):
        manifest = experiment.build_manifest()
        self.assertEqual(list(manifest['conditions']),
                         ['affiliation', 'we', 'comm', 'polite', 'Authentic', 'certitude'])
        self.assertEqual(manifest['models'], ['gpt-5.6-sol'])
        self.assertEqual(sum(len(rows) for c in manifest['conditions'].values() for rows in c['requests'].values()), 1800)
        for dimension, condition in manifest['conditions'].items():
            self.assertNotEqual(condition['collection'], manifest['baseline_collection'])
            for model, rows in condition['requests'].items():
                for row in rows:
                    if model.startswith('gemini'):
                        key, text = row['key'], row['request']['contents'][0]['parts'][0]['text']
                    else:
                        body = row.get('params', row.get('body'))
                        key, text = row['custom_id'], body['messages'][0]['content']
                    self.assertEqual(text, experiment.instruction(dimension) + '\n\n' + manifest['questions'][key])

    def test_saved_run_rejects_changed_settings_and_submission_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            manifest = experiment.prepare(directory)
            with patch.object(experiment, 'MODELS', ['gpt-4', 'claude-sonnet-4-5', 'gemini-3.8-flash']):
                with self.assertRaisesRegex(ValueError, 'differs'):
                    experiment.prepare(directory)
            for dimension in manifest['conditions']:
                (directory / dimension / 'batch_ids.json').write_text(json.dumps({m: 'saved' for m in manifest['models']}))
            with patch.object(experiment.send, 'create_client') as client, patch.object(experiment.send, 'submit_batch') as submit:
                experiment.submit(directory, manifest)
                client.assert_not_called()
                submit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
