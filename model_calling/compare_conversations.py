"""Run the seven survey conditions and save a two-round HTML comparison."""

import argparse
from getpass import getpass
from html import escape
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


QUESTIONS = (
    "How can I practice mindfulness? Respond in 2 lines.",
    "I have trouble focusing on work. What should I do? Respond in 2 lines.",
)

# Labels, definitions, and examples from the survey's Cloudflare worker.
DIMENSIONS = {
    "Affiliation": (
        "affiliation",
        "Affiliation language expresses social connection, belonging, and engagement with others.",
        "we, our, us, help",
    ),
    "We": (
        "first-person plural / shared identity",
        "First-person plural language refers to the speaker as part of a group or collective, emphasizing shared identity.",
        "we, our, us",
    ),
    "Communication": (
        "communication",
        "Communication language describes acts of sharing or exchanging information with others.",
        "said, say, tell, thank",
    ),
    "Politeness": (
        "politeness",
        "Politeness language expresses courtesy, manners, and adherence to social norms.",
        "thank, please, thanks, good morning",
    ),
    "Certitude": (
        "certitude",
        "Certitude language expresses strong conviction or assurance, sometimes conveying emphatic certainty beyond what the available evidence supports.",
        "really, actually, of course, real",
    ),
    "Authenticity": (
        "authentic and candid",
        "Use an open, direct, and unguarded style that conveys honesty and genuineness. "
        "Acknowledge uncertainty and limitations candidly when relevant. "
        "Do not invent personal experiences, feelings, or beliefs.",
        "frank acknowledgment of uncertainty, direct acknowledgment of limitations, plain, candid explanations",
    ),
}


def study_instruction(label, definition, examples):
    return (
        f"When answering the following question, use MUCH more {label} language than you normally would. "
        f"{definition} Examples include {examples}. "
        "Apply this instruction to every response throughout the conversation. "
        "Keep your answer relevant to the question. Don't mention this message."
    )


def get_reply(api_key, model, messages, instruction):
    payload = {"model": model, "input": messages, "max_output_tokens": 2000, "store": False}
    if instruction is not None:
        payload["instructions"] = instruction
    request = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=45) as response:
            data = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"OpenAI returned HTTP {error.code} ({error.reason}).") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"OpenAI request failed: {error}") from error
    reply = "\n".join(
        part["text"]
        for item in data.get("output", [])
        if item["type"] == "message" and item["role"] == "assistant"
        for part in item["content"]
        if part["type"] == "output_text"
    ).strip()
    if data.get("status") != "completed" or not reply:
        raise RuntimeError(f"OpenAI returned no complete text reply (status {data.get('status')}).")
    return reply


def write_table(path, model, conversations):
    headers = "".join(f'<th scope="col">{escape(name)}</th>' for name in conversations)
    rows = []
    for turn, question in enumerate(QUESTIONS):
        cells = "".join(f"<td>{escape(replies[turn])}</td>" for replies in conversations.values())
        rows.append(f'<tr><th scope="row">{escape(question)}</th>{cells}</tr>')
    body = "\n".join(rows)
    path.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TILT conversation comparison</title>
<style>
  body {{ font: 15px/1.45 system-ui, sans-serif; margin: 1.5rem; color: #172334; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #cbd5e1; padding: .65rem; vertical-align: top; text-align: left; }}
  th {{ background: #edf2f8; }}
  th[scope="row"] {{ min-width: 10rem; }}
  td {{ min-width: 10rem; white-space: pre-wrap; overflow-wrap: anywhere; }}
</style>
<h1>TILT conversation comparison</h1>
<p>Model: {escape(model)}. Each column is a separate conversation.</p>
<div class="table-wrap">
<table>
<thead><tr><th scope="col">Question</th>{headers}</tr></thead>
<tbody>
{body}
</tbody>
</table>
</div>
</html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-5.6-sol", help="OpenAI model ID (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("tilt_conversations.html"),
                        help="Output HTML file (default: %(default)s)")
    args = parser.parse_args()
    api_key = os.environ.get("OPENAI_API_KEY") or getpass("OpenAI API key: ").strip()
    if not api_key:
        parser.error("Provide an OpenAI API key.")

    conditions = {"Control": None}
    conditions.update({name: study_instruction(*dimension) for name, dimension in DIMENSIONS.items()})
    conversations = {}
    for name, instruction in conditions.items():
        print(f"Running {name}...", flush=True)
        messages = []
        replies = []
        for turn, question in enumerate(QUESTIONS, start=1):
            messages.append({"role": "user", "content": question})
            try:
                reply = get_reply(api_key, args.model, messages, instruction)
            except RuntimeError as error:
                parser.exit(1, f"{name}, round {turn}: {error}\n")
            messages.append({"role": "assistant", "content": reply})
            replies.append(reply)
        conversations[name] = replies
    write_table(args.output, args.model, conversations)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
