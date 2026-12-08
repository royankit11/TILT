"""Build, submit, and track requests for provider batch APIs."""

import json
import os
import re


DATASET = "PRISM_300"
TEMPERATURE = 0
TOP_P = 1.0
CLAUDE_MAX_TOKENS = 4096


def provider_for_model(model):
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gemini-"):
        return "gemini"
    if model.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")):
        return "openai"
    raise ValueError(f"Unsupported model ID: {model}")


def create_client(provider):
    # Import only the SDKs needed for submissions; dry runs need no SDK or key.
    if provider == "anthropic":
        from anthropic import Anthropic

        return Anthropic()  # ANTHROPIC_API_KEY
    if provider == "gemini":
        from google import genai

        return genai.Client(api_key=os.environ.get("GEMINI_API_KEY")
                            or os.environ.get("GOOGLE_API_KEY"))
    from openai import OpenAI

    return OpenAI()  # OPENAI_API_KEY


def make_request(model, question):
    provider = provider_for_model(model)
    if provider == "anthropic":
        if not isinstance(question["id"], str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,64}", question["id"]
        ):
            raise ValueError("Claude question IDs must be 1–64 letters, digits, underscores or hyphens")
        if CLAUDE_MAX_TOKENS < 1:
            raise ValueError("CLAUDE_MAX_TOKENS must be positive")
        return {
            "custom_id": question["id"],
            "params": {
                "model": model,
                "max_tokens": CLAUDE_MAX_TOKENS,
                "messages": [{"role": "user", "content": question["query"]}],
            },
        }
    if provider == "gemini":
        return {
            "key": question["id"],
            "request": {
                "contents": [{"role": "user", "parts": [{"text": question["query"]}]}],
                "generationConfig": {"temperature": TEMPERATURE, "topP": TOP_P},
            },
        }
    body = {
        "model": model,
        "messages": [{"role": "user", "content": question["query"]}],
    }

    # GPT-6 and GPT-5.6 do not accept temperature or top_p.
    if model in {"gpt-5.4", "gpt-5.1", "gpt-4", "gpt-3.5-turbo", "gpt-4.1", "gpt-4.1-2025-04-14"}:
        body["temperature"] = TEMPERATURE
        body["top_p"] = TOP_P
        if model in {"gpt-5.4", "gpt-5.1"}:
            body["reasoning_effort"] = "none"

    return {
        "custom_id": question["id"],
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": body,
    }


def load_batch_ids(filename):
    try:
        with open(filename, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return {}


def submit_batch(client, model, filename, batch_ids, batch_ids_file):
    provider = provider_for_model(model)
    if provider == "anthropic":
        with open(filename, encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
        batch = client.messages.batches.create(requests=requests)
        batch_id = batch.id
    elif provider == "gemini":
        uploaded = client.files.upload(file=filename, config={"mime_type": "jsonl"})
        batch = client.batches.create(
            model=model, src=uploaded.name,
            config={"display_name": f"{DATASET}_{model}"},
        )
        batch_id = batch.name
    else:
        with open(filename, "rb") as file:
            uploaded = client.files.create(file=file, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )
        batch_id = batch.id
    updated_ids = {**batch_ids, model: batch_id}
    temporary_path = f"{batch_ids_file}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(updated_ids, file, indent=2)
    os.replace(temporary_path, batch_ids_file)
    batch_ids[model] = batch_id
    print(f"Submitted {model}: {batch_id}")
