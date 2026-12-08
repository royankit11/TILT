import json
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

# Keep the scripts importable when running tests from either folder.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_calling import provider_io as retrieve


class RetrieveTests(unittest.TestCase):
    def test_provider_answers(self):
        examples = {
            "openai": {"custom_id": "q0", "response": {"status_code": 200, "body": {"choices": [{"message": {"content": "answer"}}], "usage": {"total_tokens": 8}}}},
            "anthropic": {"custom_id": "q0", "result": {"type": "succeeded", "message": {"content": [{"type": "thinking", "thinking": "private"}, {"type": "text", "text": "answer"}]}}},
            "gemini": {"key": "q0", "response": {"candidates": [{"content": {"parts": [{"text": "private", "thought": True}, {"text": "answer"}]}}], "usageMetadata": {"totalTokenCount": 8}}},
        }
        for provider, row in examples.items():
            with self.subTest(provider=provider):
                key, data = retrieve.normalize_result(provider, row)
                self.assertEqual(key, "q0")
                self.assertEqual(data["response"], "answer")
                self.assertEqual(data["status"], "completed")

    def test_failures_and_blocked_output(self):
        examples = {
            "openai": {"custom_id": "q0", "error": {"code": "expired"}},
            "anthropic": {"custom_id": "q0", "result": {"type": "expired"}},
            "gemini": {"key": "q0", "response": {"promptFeedback": {"blockReason": "SAFETY"}}},
        }
        for provider, row in examples.items():
            self.assertEqual(retrieve.normalize_result(provider, row)[1]["status"], "failed")

    def test_pending_no_download(self):
        client = MagicMock()
        client.batches.retrieve.return_value = NS(status="in_progress", errors=None)
        self.assertFalse(retrieve.fetch_results(client, "openai", "id")[1])
        client.files.content.assert_not_called()
        client.messages.batches.retrieve.return_value = NS(processing_status="in_progress")
        self.assertFalse(retrieve.fetch_results(client, "anthropic", "id")[1])
        client.messages.batches.results.assert_not_called()
        client.batches.get.return_value = NS(state=NS(name="JOB_STATE_RUNNING"), error=None)
        self.assertFalse(retrieve.fetch_results(client, "gemini", "id")[1])
        client.files.download.assert_not_called()

    def test_openai_downloads_both_files(self):
        client = MagicMock()
        client.batches.retrieve.return_value = NS(status="expired", output_file_id="out", error_file_id="err", errors=None)
        client.files.content.side_effect = [NS(text='{"custom_id":"q0"}\n'), NS(text='{"custom_id":"q1"}\n')]
        self.assertEqual(len(retrieve.fetch_results(client, "openai", "id")[2]), 2)

    def test_gemini_download_and_claude_stream(self):
        client = MagicMock()
        client.batches.get.return_value = NS(state=NS(name="JOB_STATE_SUCCEEDED"), dest=NS(file_name="files/output"), error=None)
        client.files.download.return_value = b'{"key":"q0"}\n'
        self.assertEqual(retrieve.fetch_results(client, "gemini", "batches/id")[2], [{"key": "q0"}])
        client.files.download.assert_called_once_with(file="files/output")
        client.messages.batches.retrieve.return_value = NS(processing_status="ended")
        client.messages.batches.results.return_value = [{"custom_id": "q0"}]
        self.assertEqual(retrieve.fetch_results(client, "anthropic", "id")[2], [{"custom_id": "q0"}])


if __name__ == "__main__":
    unittest.main()
