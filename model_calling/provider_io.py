"""Shared provider retrieval, response parsing, and Firebase connection helpers."""

import json
import os
from pathlib import Path

from model_calling.batch_api import DATASET, create_client, provider_for_model
from model_calling.paths import BATCH_ROOT

BATCH_DIR = BATCH_ROOT

HERE = Path(__file__).resolve().parents[1]
RUN_ID = "run1"
COLLECTION_NAME = DATASET
BATCH_IDS_FILE = Path(BATCH_DIR) / f"batch_ids_{DATASET}.json"


def as_dict(value):
    if value is None or isinstance(value, dict):
        return value
    return value.model_dump(mode="json", by_alias=True)


def json_lines(content):
    if isinstance(content, bytes):
        content = content.decode("utf-8")
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def fetch_results(client, provider, batch_id):
    """Return (state, terminal, rows, batch_error); never poll or resubmit."""
    if provider == "anthropic":
        batch = client.messages.batches.retrieve(batch_id)
        state = batch.processing_status
        rows = [as_dict(row) for row in client.messages.batches.results(batch_id)] if state == "ended" else []
        return state, state == "ended", rows, None
    if provider == "gemini":
        batch = client.batches.get(name=batch_id)
        state = getattr(batch.state, "name", batch.state)
        terminal = state in {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
        rows = []
        if terminal and batch.dest and batch.dest.file_name:
            rows = json_lines(client.files.download(file=batch.dest.file_name))
        return state, terminal, rows, as_dict(batch.error)
    batch = client.batches.retrieve(batch_id)
    terminal = batch.status in {"completed", "failed", "expired", "cancelled"}
    rows = []
    if terminal:
        for file_id in (batch.output_file_id, batch.error_file_id):
            if file_id:
                rows.extend(json_lines(client.files.content(file_id).text))
    return batch.status, terminal, rows, as_dict(batch.errors)


def normalize_result(provider, row):
    """Keep final answer text only, while preserving usage and failure details."""
    data = {"response": None, "usage": None, "model": None,
            "system_fingerprint": None, "finish_reason": None,
            "error": None, "status": "completed"}
    question_id = row.get("key") if provider == "gemini" else row.get("custom_id")
    if provider == "anthropic":
        result = row["result"]
        if result["type"] != "succeeded":
            data.update(status="failed", error=result.get("error") or {"type": result["type"]})
            return question_id, data
        body = result["message"]
        data.update(response="".join(part["text"] for part in body.get("content", []) if part.get("type") == "text"),
                    usage=body.get("usage"), model=body.get("model"), finish_reason=body.get("stop_reason"))
    elif provider == "gemini":
        body = row.get("response") or {}
        if row.get("error") or not body:
            data.update(status="failed", error=row.get("error") or {"message": "Missing response"})
            return question_id, data
        candidates = body.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        data.update(response="".join(part.get("text", "") for part in candidate.get("content", {}).get("parts", []) if not part.get("thought")),
                    usage=body.get("usageMetadata"), model=body.get("modelVersion"), finish_reason=candidate.get("finishReason"))
        if not candidates:
            data.update(status="failed", error=body.get("promptFeedback") or {"message": "No candidates returned"})
    else:
        response = row.get("response") or {}
        body = response.get("body") or {}
        if row.get("error") or response.get("status_code") != 200:
            data.update(status="failed", error=row.get("error") or body.get("error") or {"status_code": response.get("status_code")})
            return question_id, data
        choices = body.get("choices") or []
        choice = choices[0] if choices else {}
        data.update(response=choice.get("message", {}).get("content"), usage=body.get("usage"),
                    model=body.get("model"), system_fingerprint=body.get("system_fingerprint"), finish_reason=choice.get("finish_reason"))
    if data["status"] == "completed" and not data["response"]:
        data.update(status="failed", error={"message": "No answer text returned", "finish_reason": data["finish_reason"]})
    return question_id, data


def load_input_questions(model):
    # Use the submitted payload, not a question file that may have changed.
    path = Path(BATCH_DIR) / f"batch_{DATASET}_{model}.jsonl"
    questions = {}
    provider = provider_for_model(model)
    for row in json_lines(path.read_text(encoding="utf-8")):
        if provider == "gemini":
            question_id = row["key"]
            query = row["request"]["contents"][0]["parts"][0]["text"]
        else:
            question_id = row["custom_id"]
            body = row["params"] if provider == "anthropic" else row["body"]
            query = body["messages"][0]["content"]
        validate_document_id(question_id)
        if question_id in questions:
            raise ValueError(f"Duplicate question ID: {question_id}")
        questions[question_id] = query
    if not questions:
        raise ValueError(f"Empty input file: {path}")
    return questions


def validate_document_id(value):
    if not isinstance(value, str) or not value or "/" in value or value in {".", ".."}:
        raise ValueError(f"Invalid Firestore document ID: {value!r}")


def connect_firestore():
    import firebase_admin
    from firebase_admin import credentials, firestore

    credential_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    cred = credentials.Certificate(credential_path) if credential_path else credentials.ApplicationDefault()
    app = firebase_admin.initialize_app(cred)
    return firestore.client(app=app)
