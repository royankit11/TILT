"""Submit or download official provider batches for the leaderboard."""

import argparse
import fcntl
import json
import os

from model_calling import batch_api
from model_calling import leaderboard_direct, provider_io
from tilt.score_batches import save_json


def import_batch(manifest, batch_id, clients, directory):
    model = manifest['model']
    provider = manifest['provider']
    if provider not in clients:
        clients[provider] = leaderboard_direct.make_client(provider)
    state, terminal, rows, error = provider_io.fetch_results(clients[provider], provider, batch_id)
    if not terminal or error:
        raise ValueError(f'{model}: batch {batch_id} is {state}; check its provider status')
    replies = dict(provider_io.normalize_result(provider, row) for row in rows)
    if len(rows) != len(replies) or replies.keys() != manifest['requests'].keys():
        raise ValueError(f'{model}: expected exactly one reply per PRISM300 prompt')
    if any(reply['status'] != 'completed' for reply in replies.values()):
        raise ValueError(f'{model}: batch contains failed replies')
    saved_manifest = directory / 'manifest.json'
    if saved_manifest.exists() and json.loads(saved_manifest.read_text()) != manifest:
        raise ValueError(f'{model}: the response directory belongs to a different request manifest')
    save_json(saved_manifest, manifest)
    for question_id, reply in replies.items():
        reply.update(model_id=model, provider=provider, batch_id=batch_id,
                     run_id=directory.parent.name,
                     requested_model=manifest['requests'][question_id]['model'])
        save_json(directory / 'responses' / f'{question_id}.json', reply)


def main():
    models = {
        model: route for model, route in leaderboard_direct.MODELS.items()
        if route.provider in {'openai', 'gemini', 'anthropic'}
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', 'download'))
    parser.add_argument('--models', nargs='+', choices=models, required=True)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error('--models must be unique')
    manifests = {model: leaderboard_direct.build_manifest(model) for model in args.models}
    providers = {manifest['provider'] for manifest in manifests.values()}
    missing = sorted(leaderboard_direct.ENDPOINTS[provider][1] for provider in providers
                     if not os.environ.get(leaderboard_direct.ENDPOINTS[provider][1]))
    if missing:
        parser.error('Set the required environment variables: ' + ', '.join(missing))

    output = provider_io.BATCH_ROOT / 'leaderboard_batch'
    output.mkdir(parents=True, exist_ok=True)
    ids_file = output / 'batch_ids.json'
    with (output / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, 'Another leaderboard batch submission is running.\n')
        batch_ids = batch_api.load_batch_ids(ids_file)
        clients = {}
        if args.action == 'download':
            unsubmitted = [model for model in args.models if model not in batch_ids]
            if unsubmitted:
                parser.error('No saved batch ID for: ' + ', '.join(unsubmitted))
            for model in args.models:
                directory = leaderboard_direct.DEFAULT_OUTPUT / model
                import_batch(manifests[model], batch_ids[model], clients, directory)
                print(f'Downloaded {model}: {directory}')
            return
        for model, manifest in manifests.items():
            if model in batch_ids:
                print(f'Already submitted {model}: {batch_ids[model]}')
                continue

            provider = manifest['provider']
            marker = output / f'{model}.submission_pending'
            if marker.exists():
                parser.error(f'{model}: check the provider and recover its batch ID before retrying')
            path = output / f'{model}.jsonl'
            with path.open('w', encoding='utf-8') as file:
                for question_id, body in manifest['requests'].items():
                    if provider == 'gemini':
                        request = {'key': question_id, 'request': {'contents': body['contents']}}
                    elif provider == 'anthropic':
                        request = {'custom_id': question_id, 'params': body}
                    else:
                        request = {'custom_id': question_id, 'method': 'POST',
                                   'url': '/v1/chat/completions', 'body': body}
                    file.write(json.dumps(request) + '\n')

            if provider not in clients:
                clients[provider] = leaderboard_direct.make_client(provider)
            with marker.open('x') as handle:
                handle.write('Submission started. Check the provider before retrying.\n')
            batch_api.submit_batch(clients[provider], model, str(path), batch_ids, ids_file)
            marker.unlink()


if __name__ == '__main__':
    main()
