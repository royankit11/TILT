"""Isolated PRISM300 temporal/frontier experiment; submit, then collect locally."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

from model_calling.paths import QUESTION_FILE
from pathlib import Path

from model_calling import batch_api as sender
from tilt import score_batches as scoring
from model_calling import provider_io as io

# A new experiment needs a new collection name. This one does not reuse old batches.
ACTION = 'collect'  # prepare, submit, collect
COLLECTION = 'PRISM300_temporal_frontier_20261011'
RUN_ID = 'run1'
REPLACED_MODEL = 'gpt-4.5-preview'
REPLACEMENT_MODEL = 'gpt-4.1-2025-04-14'
MODELS = [
    'gpt-6-astra', 'gpt-5.6-sol', 'gpt-5.4', 'gpt-5.1',
    REPLACEMENT_MODEL, 'gpt-4o', 'gpt-4', 'gpt-3.5-turbo',
    'claude-opus-5-5', 'gemini-3.8-flash',
]
EXTENSION_MODELS = ('gpt-6-sol', 'gpt-6.1-sol', 'gpt-6.2-sol', 'gpt-6.2-astra')
EXTENSION_MANIFEST = 'manifest_gpt6_extension.json'
EXTENSION_OUTPUT = 'run1_gpt6_extension'
TEMPERATURE = 0
TOP_P = 1.0
OPUS_MAX_TOKENS = 32768


def prepare(root):
    questions = json.loads(QUESTION_FILE.read_text(encoding='utf-8'))
    if len(questions) != 300 or len({q['id'] for q in questions}) != 300:
        raise ValueError('Expected exactly 300 unique PRISM questions')
    if not MODELS or len(set(MODELS)) != len(MODELS):
        raise ValueError('Models must be unique')
    for q in questions:
        io.validate_document_id(q['id'])
    sender.TEMPERATURE, sender.TOP_P = TEMPERATURE, TOP_P
    sender.CLAUDE_MAX_TOKENS = OPUS_MAX_TOKENS
    requests = {m: [sender.make_request(m, q) for q in questions] for m in MODELS}
    manifest = {
        'collection': COLLECTION, 'run_id': RUN_ID, 'models': MODELS,
        'questions': questions, 'requests': requests, 'dictionary': 'LIWC22',
        'upload_all_liwc': True,
        'notes': 'Original PRISM prompts; existing provider-specific sampling settings. '
                 'Opus output budget matches frontier stability suite. '
                 'GPT models define temporal cohort; three frontier models define cross-provider cohort.',
    }
    path = root / 'manifest.json'
    saved = json.loads(path.read_text()) if path.exists() else None
    amendment = False
    if saved and REPLACED_MODEL in saved['models'] and REPLACEMENT_MODEL not in saved['models']:
        # The user authorized exactly this substitution; every other frozen setting must match.
        expected = {**saved,
                    'models': [REPLACEMENT_MODEL if m == REPLACED_MODEL else m for m in saved['models']],
                    'requests': {m: rows for m, rows in saved['requests'].items() if m != REPLACED_MODEL}}
        expected['requests'][REPLACEMENT_MODEL] = requests[REPLACEMENT_MODEL]
        if scoring.digest(expected) != scoring.digest(manifest):
            raise ValueError('Replacement would also change other frozen settings; refusing amendment')
        amendment = True
        manifest['amendments'] = [{
            'replaced_model': REPLACED_MODEL, 'replacement_model': REPLACEMENT_MODEL,
            'reason': 'User-authorized replacement of retired GPT-4.5 after all requests failed.',
            'previous_manifest': 'manifest_before_gpt41.json',
            'previous_manifest_hash': scoring.digest(saved),
        }]
    elif saved:
        if saved.get('amendments'):
            manifest['amendments'] = saved['amendments']
        if scoring.digest(saved) != scoring.digest(manifest):
            raise ValueError('Settings differ from frozen run; choose a new collection name')
    root.mkdir(parents=True, exist_ok=True)
    for model, rows in requests.items():
        batch_path = root / f'batch_{COLLECTION}_{model}.jsonl'
        content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
        if batch_path.exists():
            if batch_path.read_text(encoding='utf-8') != content:
                raise ValueError(f'Frozen request file changed: {batch_path}')
        else:
            batch_path.write_text(content, encoding='utf-8')
    if amendment:
        archive = root / 'manifest_before_gpt41.json'
        if archive.exists() and scoring.digest(json.loads(archive.read_text())) != scoring.digest(saved):
            raise ValueError('Original manifest archive differs; refusing to overwrite')
        if not archive.exists():
            scoring.save_json(archive, saved)
        scoring.save_json(path, manifest)
        print('Amended active models: GPT-4.1 replaces GPT-4.5. Original manifest and batch IDs preserved.')
    elif not path.exists():
        scoring.save_json(path, manifest)
    return manifest


def prepare_extension(root):
    base = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    questions = base['questions']
    if len(questions) != 300 or len({q['id'] for q in questions}) != 300:
        raise ValueError('Expected exactly 300 unique frozen PRISM questions')
    template = base['requests']['gpt-6-astra']
    if [row['custom_id'] for row in template] != [q['id'] for q in questions]:
        raise ValueError('GPT-6 Astra request IDs differ from the frozen PRISM question IDs')
    requests = {
        model: [{**row, 'body': {**row['body'], 'model': model}} for row in template]
        for model in EXTENSION_MODELS
    }
    manifest = {**base, 'models': [*base['models'], *EXTENSION_MODELS],
                'requests': {**base['requests'], **requests}}
    path = root / EXTENSION_MANIFEST
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Frozen GPT-6 extension manifest differs from the requested setup')
    for model, rows in requests.items():
        batch_path = root / f'batch_{COLLECTION}_{model}.jsonl'
        content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
        if batch_path.exists():
            if batch_path.read_text(encoding='utf-8') != content:
                raise ValueError(f'Frozen request file changed: {batch_path}')
        else:
            batch_path.write_text(content, encoding='utf-8')
    if not path.exists():
        scoring.save_json(path, manifest)
    return manifest


def main(action=None, models=None, extension=False):
    action = action or ACTION
    root = io.BATCH_ROOT / 'temporal' / COLLECTION
    ids_path = root / f'batch_ids_{COLLECTION}.json'
    allowed = EXTENSION_MODELS if extension else MODELS
    selected = allowed if models is None else models
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(allowed):
        raise ValueError('Select unique active experiment models')
    if action == 'collect':
        manifest = json.loads((root / (EXTENSION_MANIFEST if extension else 'manifest.json')).read_text(encoding='utf-8'))
        io.DATASET = manifest['collection']
        io.BATCH_DIR = str(root)
        io.BATCH_IDS_FILE = ids_path
        scoring.COLLECTION_NAME = manifest['collection']
        scoring.RUN_ID = manifest['run_id']
        scoring.UPLOAD = True
        scoring.WRITE_QUESTIONS = not extension
        scoring.UPLOAD_ALL_LIWC = True
        ids = sender.load_batch_ids(str(ids_path))
        missing = (set(selected) if extension else set(manifest['models'])) - ids.keys()
        if extension and missing:
            raise ValueError('Submit the selected models first: ' + ', '.join(sorted(missing)))
        if missing:
            print('Not yet submitted:', ', '.join(sorted(missing)))
        scoring.main(models=selected)
        return
    manifest = prepare_extension(root) if extension else prepare(root)
    print(f"Prepared {len(manifest['questions'])} questions x {len(allowed)} models; "
          f"Firebase destination: {COLLECTION}. All LIWC dimensions will be uploaded.")
    if action == 'prepare':
        print('No API requests or Firebase writes. Ready to submit.')
        return
    if action != 'submit':
        raise ValueError(f'Unknown action: {action}')
    ids = sender.load_batch_ids(str(ids_path))
    remaining = [m for m in selected if m not in ids]
    # Validate all necessary SDKs/keys before starting paid submissions.
    clients = {p: sender.create_client(p) for p in sorted({sender.provider_for_model(m) for m in remaining})}
    for model in remaining:
        if extension or model == REPLACEMENT_MODEL:
            clients['openai'].models.retrieve(model)
    sender.DATASET = COLLECTION
    for model in remaining:
        marker = root / f'{model}.submission_pending'
        if marker.exists():
            raise RuntimeError(f'Interrupted submission for {model}. Check provider jobs and recover '
                               f'its ID in {ids_path} before retrying; marker: {marker}')
        with marker.open('x', encoding='utf-8') as stream:
            stream.write('Submission started. Check provider before retrying.\n')
        sender.submit_batch(clients[sender.provider_for_model(model)], model,
                            str(root / f'batch_{COLLECTION}_{model}.jsonl'), ids, str(ids_path))
        marker.unlink()
    print('Saved batch IDs. Once complete, open LIWC-22 and run with --action collect.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('prepare', 'submit', 'collect'), default=ACTION)
    parser.add_argument('--models', nargs='+', help='Submit/collect only these active models')
    parser.add_argument('--gpt6-extension', action='store_true', help='Target only the four GPT-6 extension models')
    args = parser.parse_args()
    main(args.action, args.models, args.gpt6_extension)
