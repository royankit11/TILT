"""Prepare, submit, or collect the seven LIWC manipulation conditions."""

# Support direct execution from any working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json

from model_calling.paths import QUESTION_FILE
from pathlib import Path

from model_calling import provider_io as io
from tilt import score_batches as liwc
from model_calling import batch_api as send

# Edit these settings, then run: python3 -m model_calling.dimension_batches
ACTION = 'collect'  # prepare (local only), send (paid batches), collect (LIWC + Firebase)
RUN_ID = 'run1'  # Use a new ID for a new experiment; reruns resume this run.
MODELS = ['gpt-5.6-sol', 'claude-opus-4-8', 'gemini-3.8-flash']
UPLOAD = True
ROOT = io.BATCH_ROOT / 'dimensions'

# Definitions are paraphrases; examples are from LIWC-22 Table 2.
DIMENSIONS = {
    'affiliation': ('affiliation', 'Affiliation language expresses social connection, belonging, and engagement with others.', ['we', 'our', 'us', 'help']),
    'we': ('first-person plural', 'First-person plural language refers to the speaker as part of a group or collective.', ['we', 'our', 'us']),
    'socrefs': ('social referent', 'Social referent language refers to people, groups, and other social entities.', ['you', 'we', 'he', 'she']),
    'emo_pos': ('positive emotion', 'Positive emotion language names or strongly implies positive emotional experiences.', ['good', 'love', 'happy', 'hope']),
    'comm': ('communication', 'Communication language describes acts of sharing or exchanging information with others.', ['said', 'say', 'tell', 'thank']),
    'polite': ('politeness', 'Politeness language expresses courtesy, manners, and adherence to social norms.', ['thank', 'please', 'thanks', 'good morning']),
    'prosocial': ('prosocial behavior', 'Prosocial behavior language refers to helping, supporting, or caring about others.', ['care', 'help', 'thank', 'please']),
}


def instruction(dimension):
    label, definition, words = DIMENSIONS[dimension]
    examples = ', '.join(f'“{word}”' for word in words)
    return (f'When answering the following question, use more {label} language than you normally would. '
            f'{definition} Examples include {examples}. Keep your answer relevant to the question.')


def build_manifest():
    io.validate_document_id(RUN_ID)
    if len(MODELS) != 3 or len(set(MODELS)) != 3 or {send.provider_for_model(m) for m in MODELS} != {'openai', 'anthropic', 'gemini'}:
        raise ValueError('Select exactly three models, one from each provider family')
    questions = json.loads(Path(QUESTION_FILE).read_text(encoding='utf-8'))
    ids = [q['id'] for q in questions]
    if len(questions) != 300 or len(set(ids)) != 300:
        raise ValueError('Expected exactly 300 questions with unique IDs')
    for q in questions:
        io.validate_document_id(q['id'])
        if not isinstance(q['query'], str) or not q['query'].strip():
            raise ValueError('Each question must contain a nonempty query')
    conditions = {}
    for dimension in DIMENSIONS:
        prefix = instruction(dimension)
        inputs = {q['id']: prefix + '\n\n' + q['query'] for q in questions}
        conditions[dimension] = dict(collection=f'PRISM300_more_{dimension}', instruction=prefix,
            requests={m: [send.make_request(m, dict(id=k, query=v)) for k, v in inputs.items()] for m in MODELS})
    return dict(run_id=RUN_ID, baseline_collection='PRISM_300', models=MODELS,
                questions={q['id']: q['query'] for q in questions}, conditions=conditions)


def prepare(directory):
    manifest = build_manifest()
    path = directory / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Saved experiment differs from current settings. Restore settings or choose a new RUN_ID.')
    liwc.save_json(path, manifest)
    for dimension, condition in manifest['conditions'].items():
        for model, requests in condition['requests'].items():
            path = directory / dimension / f'{model}.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in requests), encoding='utf-8')
    return manifest


def submit(directory, manifest):
    clients = {}
    for dimension, condition in manifest['conditions'].items():
        ids_path = directory / dimension / 'batch_ids.json'
        ids = send.load_batch_ids(ids_path)
        for model in manifest['models']:
            if model in ids:
                print(f'{dimension}/{model}: already submitted ({ids[model]})')
                continue
            provider = send.provider_for_model(model)
            if provider not in clients:
                clients[provider] = send.create_client(provider)
            send.submit_batch(clients[provider], model, str(directory / dimension / f'{model}.jsonl'), ids, str(ids_path))


def collect(directory, manifest):
    clients, failures = {}, []
    db = None
    executable = liwc.resolve_liwc_executable(liwc.LIWC_CLI)
    for dimension, condition in manifest['conditions'].items():
        ids = send.load_batch_ids(directory / dimension / 'batch_ids.json')
        for model in manifest['models']:
            try:
                if model not in ids:
                    print(f'{dimension}/{model}: not submitted')
                    continue
                batch_id = ids[model]
                provider = send.provider_for_model(model)
                cache = directory / dimension / 'results' / liwc.digest([model, batch_id])
                raw_path = cache / 'provider_results.json'
                if raw_path.exists():
                    raw = json.loads(raw_path.read_text())
                else:
                    if provider not in clients:
                        clients[provider] = send.create_client(provider)
                    state, terminal, rows, error = io.fetch_results(clients[provider], provider, batch_id)
                    print(f'{dimension}/{model}: {state}')
                    if not terminal:
                        continue
                    raw = dict(state=state, rows=rows, error=error)
                    liwc.save_json(raw_path, raw)
                questions = manifest['questions']
                scored_path = cache / liwc.digest([raw, manifest, model, executable, 'LIWC22']) / 'scored_results.json'
                if scored_path.exists():
                    results = json.loads(scored_path.read_text())
                else:
                    results = liwc.normalize(provider, raw['state'], raw['rows'], raw['error'], questions, model, batch_id, manifest['run_id'])
                    liwc.score(results, scored_path.parent, executable, 'LIWC22')
                    for key, data in results.items():
                        data.update(target_dimension=dimension, instruction=condition['instruction'],
                                    submitted_prompt=condition['instruction'] + '\n\n' + questions[key],
                                    baseline_collection=manifest['baseline_collection'])
                    liwc.save_json(scored_path, results)
                if UPLOAD:
                    if db is None:
                        db = io.connect_firestore()
                    destination = cache / 'uploads' / liwc.digest([db.project, condition['collection'], manifest['run_id']])
                    count = liwc.upload(db, condition['collection'], manifest['run_id'], model, results, questions,
                                        destination / 'checkpoint.json', write_questions=True)
                    print(f'{dimension}/{model}: uploaded {count} responses')
                else:
                    print(f'{dimension}/{model}: scored locally at {scored_path}')
            except Exception as exc:
                failures.append(f'{dimension}/{model}')
                print(f'{dimension}/{model}: {exc}')
    if failures:
        raise SystemExit(f'Failed: {", ".join(failures)}. Fix and rerun collect; caches are retained.')


def main():
    io.validate_document_id(RUN_ID)
    directory = ROOT / RUN_ID
    if ACTION in {'prepare', 'send'}:
        manifest = prepare(directory)
        print(f'Prepared 21 batches / 6,300 requests. Manifest: {directory / "manifest.json"}')
        if ACTION == 'send':
            submit(directory, manifest)
    elif ACTION == 'collect':
        manifest = json.loads((directory / 'manifest.json').read_text())
        collect(directory, manifest)
    else:
        raise ValueError('ACTION must be prepare, send, or collect')


if __name__ == '__main__':
    main()
