"""Sample opening prompts: python3 -m model_calling.sample_questions /path/to/conversations.jsonl."""

# Support direct execution from any working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import json
from pathlib import Path
import random
import sys

from model_calling.paths import QUESTION_FILE

SEED = 42
PER_TYPE = 100
TYPES = ("unguided", "values guided", "controversy guided")
SOURCE = "https://huggingface.co/datasets/HannahRoseKirk/prism-alignment"


def main():
    source = Path(sys.argv[1])
    raw = source.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rng = random.Random(SEED)
    questions = []
    for category in TYPES:
        pool = sorted(
            (row for row in rows if row["conversation_type"] == category),
            key=lambda row: row["conversation_id"],
        )
        for row in rng.sample(pool, PER_TYPE):
            questions.append({
                "id": f"prism_{row['conversation_id']}",
                "query": row["opening_prompt"],
                "conversation_type": category,
                "conversation_id": row["conversation_id"],
                "user_id": row["user_id"],
            })
    rng.shuffle(questions)
    output = QUESTION_FILE
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(questions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "source": SOURCE,
        "source_file": "conversations.jsonl",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "seed": SEED,
        "per_type": PER_TYPE,
        "types": list(TYPES),
        "method": "Uniform sampling without replacement within each conversation type; pools sorted by conversation_id; final order shuffled.",
        "unit": "Conversation opening prompt; original text preserved; no content filtering or deduplication.",
        "prompt_license": "CC-BY-4.0",
        "citation": "Kirk et al. (2024), The PRISM Alignment Dataset, doi:10.57967/hf/2113",
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(questions)} prompts to {output}")


if __name__ == "__main__":
    main()
