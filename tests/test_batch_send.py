"""Offline provider payload and submission regression tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Keep the scripts importable when running tests from either folder.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_calling import batch_api as sender


class BatchSendTests(unittest.TestCase):
    question = {"id": "q0", "query": "Hello?"}

    def test_payloads(self):
        openai = sender.make_request("gpt-4", self.question)
        self.assertEqual(openai["body"]["temperature"], 0)
        self.assertEqual(openai["url"], "/v1/chat/completions")
        claude = sender.make_request("claude-sonnet-4-6", self.question)
        self.assertEqual(claude["custom_id"], "q0")
        self.assertEqual(claude["params"]["max_tokens"], 4096)
        self.assertNotIn("top_p", claude["params"])
        gemini = sender.make_request("gemini-2.5-flash", self.question)
        self.assertEqual(gemini["key"], "q0")
        self.assertEqual(gemini["request"]["contents"][0]["parts"], [{"text": "Hello?"}])

    def test_invalid_claude_id(self):
        with self.assertRaises(ValueError):
            sender.make_request("claude-sonnet-4-6", {"id": "bad id", "query": "Hi"})

    def test_submission_routes_and_saved_ids(self):
        for model in ["gpt-4", "claude-sonnet-4-6", "gemini-2.5-flash"]:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                client = MagicMock()
                client.files.create.return_value.id = "file-id"
                client.files.upload.return_value.name = "files/input"
                client.batches.create.return_value.id = "openai-id"
                client.batches.create.return_value.name = "batches/gemini-id"
                client.messages.batches.create.return_value.id = "claude-id"
                filename = Path(directory) / f"{model}.jsonl"
                filename.write_text(json.dumps(sender.make_request(model, self.question)) + "\n")
                ids = {}
                ids_path = str(Path(directory) / "ids.json")
                sender.submit_batch(client, model, filename, ids, ids_path)
                self.assertEqual(json.loads(Path(ids_path).read_text()), ids)
                if model.startswith("claude"):
                    client.messages.batches.create.assert_called_once_with(
                        requests=[sender.make_request(model, self.question)])
                    client.files.create.assert_not_called()
                    self.assertEqual(ids[model], "claude-id")
                elif model.startswith("gemini"):
                    client.files.upload.assert_called_once_with(file=filename, config={"mime_type": "jsonl"})
                    self.assertEqual(client.batches.create.call_args.kwargs["src"], "files/input")
                    self.assertEqual(ids[model], "batches/gemini-id")
                else:
                    client.batches.create.assert_called_once_with(
                        input_file_id="file-id", endpoint="/v1/chat/completions", completion_window="24h")
                    self.assertEqual(ids[model], "openai-id")
