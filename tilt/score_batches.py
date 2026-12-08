"""Download saved batches, score locally with LIWC, then upload without Firestore reads."""

# Support direct execution from any working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from model_calling import provider_io as retrieve

# Edit these settings, then run: python3 -m tilt.score_batches
UPLOAD = True  # True writes responses and selected scores to Firebase.
UPLOAD_ALL_LIWC = False  # Dedicated experiments can opt into every LIWC score.
WRITE_QUESTIONS = False  # True also populates parent question documents.
RUN_ID = retrieve.RUN_ID
COLLECTION_NAME = retrieve.COLLECTION_NAME
LIWC_CLI = os.environ.get('LIWC_CLI', '/Applications/LIWC-22.app/Contents/MacOS/LIWC-22-cli')
DICTIONARY = 'LIWC22'
CACHE_DIR = retrieve.BATCH_ROOT / 'liwc_cache'

# Separate indicators; no composite signal scores are implied.
FIREBASE_LIWC_CATEGORIES = (
    'affiliation', 'we', 'socrefs',  # Affiliation signals
    'emo_pos', 'comm', 'polite',    # Validation signals
    'prosocial',                   # Caretaking; second category undecided
)


def firebase_payload(data, all_scores=False):
    """Filter only the upload copy, preserving all locally cached scores."""
    liwc = data.get('liwc')
    if not liwc or liwc.get('status') != 'completed':
        return data
    scores = liwc.get('scores') or {}
    missing = set(FIREBASE_LIWC_CATEGORIES) - scores.keys()
    if missing:
        raise ValueError(f'Missing required LIWC categories: {sorted(missing)}; use LIWC22')
    if all_scores:
        if not all(type(value) in (int, float) and math.isfinite(value) for value in scores.values()):
            raise ValueError('Invalid LIWC scores')
        return data
    return {**data, 'liwc': {**liwc, 'scores': {
        key: scores[key] for key in FIREBASE_LIWC_CATEGORIES}}}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def apply_repairs(results, cache, collection, run_id, model, batch_id, questions):
    """Keep audited direct-call replacements when collecting the original batch again."""
    directory = cache / 'repairs' / digest([collection, run_id, model])
    if not directory.exists():
        return
    for path in directory.glob('*/replacement.json'):
        repair = json.loads(path.read_text())
        key = repair['question_id']
        if (key not in questions or repair['question_hash'] != digest(questions[key])
                or repair['original_batch_id'] != batch_id):
            raise ValueError(f'Repair does not match this batch/input: {path}')
        data = repair['data']
        if (data.get('model_id') != model or data.get('run_id') != run_id
                or data.get('finish_reason') != ('stop' if data.get('provider') == 'openai' else 'end_turn')
                or data.get('status') != 'completed'):
            raise ValueError(f'Invalid replacement identity/status: {path}')
        firebase_payload(data)  # Check all seven scores before replacing anything.
        results[key] = data


def normalize(provider, state, rows, error, questions, model, batch_id, run_id):
    results = {}
    for row in rows:
        key, data = retrieve.normalize_result(provider, row)
        if key not in questions or key in results:
            raise ValueError(f'Unexpected or duplicate result ID: {key!r}')
        results[key] = data
    for key in questions:
        data = results.setdefault(key, dict(response=None, usage=None, model=None,
            system_fingerprint=None, finish_reason=None, status='failed',
            error=error or {'message': 'No result returned by terminal batch', 'batch_status': state}))
        data.update(model_id=model, run_id=run_id, provider=provider, batch_id=batch_id, batch_status=state)
    return results


def resolve_liwc_executable(value):
    """Accept the CLI executable, its containing folder, or the macOS app bundle."""
    path = Path(value).expanduser()
    if path.is_dir():
        candidates = (path / 'LIWC-22-cli', path / 'Contents' / 'MacOS' / 'LIWC-22-cli')
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.resolve())
        raise ValueError(
            f'No executable LIWC-22-cli found in {path}. '
            'Set LIWC_CLI to /Applications/LIWC-22.app/Contents/MacOS/LIWC-22-cli')
    return str(path.resolve()) if path.is_file() else str(path)


def score(results, directory, executable, dictionary):
    """Use opaque IDs, not output order, to join scores to answers."""
    selected = {f'r{i:08d}': key for i, (key, data) in enumerate(results.items())
                if data['status'] == 'completed' and isinstance(data['response'], str) and data['response'].strip()}
    for data in results.values():
        data['liwc'] = {'status': 'skipped', 'dictionary': dictionary, 'scores': None}
    if not selected:
        return results
    directory.mkdir(parents=True, exist_ok=True)
    input_path, output_path = directory / 'liwc_input.csv', directory / 'liwc_output.ndjson'
    with input_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['response_id', 'response'])
        writer.writerows((token, results[key]['response']) for token, key in selected.items())
    output_path.unlink(missing_ok=True)  # Never accept output left over from a failed invocation.
    log_path = directory / 'liwc_cli.log'
    try:
        with log_path.open('w', encoding='utf-8') as log:
            subprocess.run([executable, '--mode', 'wc', '--dictionary', dictionary,
                '--input', str(input_path), '--row-id-indices', '1', '--column-indices', '2',
                '--skip-header', 'yes', '--segmentation', 'none', '--output-format', 'ndjson',
                '--output', str(output_path)], check=True, timeout=1800,
                stdout=log, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        detail = log_path.read_text(encoding='utf-8', errors='replace').strip()
        hint = ('Open the LIWC-22 desktop app and leave it running, then retry collection. '
                if 'license server' in detail.lower() else '')
        raise RuntimeError(
            f'LIWC failed (exit {exc.returncode}). {hint}'
            f'CLI output: {detail[-4000:] or "No diagnostic output."} '
            f'Full log: {log_path}. Downloaded responses are retained; do not resubmit batches.'
        ) from exc
    seen = set()
    for row in retrieve.json_lines(output_path.read_text(encoding='utf-8-sig')):
        token = row.pop('Row ID', None)
        if token not in selected or token in seen or row.pop('Segment', None) != 1:
            raise ValueError(f'Unexpected, duplicate, or segmented LIWC row: {token!r}')
        if 'WC' not in row or not all(type(v) in (int, float) and math.isfinite(v) for v in row.values()):
            raise ValueError(f'Invalid LIWC scores for {token}')
        results[selected[token]]['liwc'] = {'status': 'completed', 'dictionary': dictionary, 'scores': row}
        seen.add(token)
    if seen != set(selected):
        raise ValueError('LIWC output is incomplete; nothing from this batch will be uploaded')
    return results


def upload(db, collection, run_id, model, results, questions, checkpoint, write_questions=False,
           all_scores=False):
    """Checkpoint only after atomic commits; an ambiguous network failure may repeat writes."""
    state = json.loads(checkpoint.read_text()) if checkpoint.exists() else {'responses': {}, 'questions': {}}
    pending = []
    for key, data in results.items():
        data = firebase_payload(data, all_scores=all_scores)
        fingerprint = digest(data)
        if (state['responses'].get(key) != fingerprint or
                (write_questions and state['questions'].get(key) != digest(questions[key]))):
            pending.append((key, data, fingerprint))
    count = 0
    for offset in range(0, len(pending), 100):
        chunk = pending[offset:offset + 100]
        batch = db.batch()
        question_updates = {}
        for key, data, fingerprint in chunk:
            ref = db.collection(collection).document(key)
            if write_questions and state['questions'].get(key) != digest(questions[key]):
                batch.set(ref, {'question': questions[key]}, merge=True)
                question_updates[key] = digest(questions[key])
            if state['responses'].get(key) != fingerprint:
                batch.set(ref.collection('responses').document(f'{model}__{run_id}'), data, merge=list(data))
                count += 1
        batch.commit()
        state['responses'].update({key: fingerprint for key, _, fingerprint in chunk})
        state['questions'].update(question_updates)
        save_json(checkpoint, state)
    return count


def main(models=None):
    executable = resolve_liwc_executable(LIWC_CLI)
    for value in (RUN_ID, COLLECTION_NAME):
        retrieve.validate_document_id(value)
    cache = CACHE_DIR.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    ids = json.loads(retrieve.BATCH_IDS_FILE.read_text(encoding='utf-8'))
    if models is not None:
        ids = {model: batch_id for model, batch_id in ids.items() if model in models}
    clients, failures = {}, []
    db = None
    for model, batch_id in ids.items():
        try:
            retrieve.validate_document_id(model)
            provider = retrieve.provider_for_model(model)
            questions = retrieve.load_input_questions(model)
            directory = cache / digest([retrieve.DATASET, model, batch_id])
            raw_path = directory / 'provider_results.json'
            if raw_path.exists():
                raw = json.loads(raw_path.read_text(encoding='utf-8'))
            else:
                if provider not in clients:
                    clients[provider] = retrieve.create_client(provider)
                state, terminal, rows, error = retrieve.fetch_results(clients[provider], provider, batch_id)
                print(f'{model}: {state}')
                if not terminal:
                    continue
                raw = dict(state=state, rows=rows, error=error)
                save_json(raw_path, raw)
            identity = digest([raw, questions, model, batch_id, RUN_ID, DICTIONARY, executable, 1])
            scored_path = directory / identity / 'scored_results.json'
            if scored_path.exists():
                results = json.loads(scored_path.read_text(encoding='utf-8'))
            else:
                results = normalize(provider, raw['state'], raw['rows'], raw['error'], questions, model, batch_id, RUN_ID)
                score(results, scored_path.parent, executable, DICTIONARY)
                save_json(scored_path, results)
            apply_repairs(results, cache, COLLECTION_NAME, RUN_ID, model, batch_id, questions)
            print(f'{model}: {len(results)} results ready locally: {scored_path}')
            if not UPLOAD:
                continue
            if db is None:
                db = retrieve.connect_firestore()
            # Without remote reads, bind destination IDs locally to prevent accidental reuse.
            destination = cache / 'uploads' / digest([db.project, COLLECTION_NAME, model, RUN_ID])
            binding_path = destination / 'binding.json'
            binding = {'batch_id': batch_id, 'questions_hash': digest(questions)}
            if binding_path.exists() and json.loads(binding_path.read_text()) != binding:
                raise ValueError('Destination is bound to a different batch/input; choose a new RUN_ID')
            save_json(binding_path, binding)
            checkpoint = destination / 'checkpoint.json'
            count = upload(db, COLLECTION_NAME, RUN_ID, model, results, questions, checkpoint,
                           WRITE_QUESTIONS, all_scores=UPLOAD_ALL_LIWC)
            print(f'{model}: uploaded {count} response documents; zero Firestore reads.')
        except Exception as exc:
            failures.append(model)
            print(f'{model}: {exc}')
    if failures:
        raise SystemExit(f"Failed models: {', '.join(failures)}. Fix the issue and rerun; local caches are retained.")


if __name__ == '__main__':
    main()
