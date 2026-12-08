"""Audit saved online replies and retrieve provider batch results read-only."""

from collections import Counter
import json
import os

from model_calling import leaderboard_direct
from model_calling import provider_io


def report(model, expected, rows, state):
    ids = Counter(question_id for question_id, _ in rows)
    failed = sum(result.get('status') != 'completed' or bool(result.get('error'))
                 for _, result in rows)
    missing = len(expected - ids.keys())
    unexpected = len(ids.keys() - expected)
    duplicates = sum(count - 1 for count in ids.values())
    reasons = Counter(result['finish_reason'] for _, result in rows
                      if result.get('finish_reason') in {
                          'length', 'MAX_TOKENS', 'max_tokens', 'content_filter', 'SAFETY',
                      })
    print(f'{model} [{state}]: {len(rows)}/{len(expected)} rows, {missing} missing, '
          f'{failed} failed, {duplicates} duplicates, {unexpected} unexpected')
    if reasons:
        print(f'  Finish reasons to review: {dict(reasons)}')


def main():
    expected = {row['id'] for row in json.loads(leaderboard_direct.QUESTION_FILE.read_text())}
    print('Online collection')
    for model, route in leaderboard_direct.MODELS.items():
        if route.provider != 'huggingface' or not (leaderboard_direct.DEFAULT_OUTPUT / model).is_dir():
            continue
        paths = sorted((leaderboard_direct.DEFAULT_OUTPUT / model / 'responses').glob('*.json'))
        report(model, expected, [(path.stem, json.loads(path.read_text())) for path in paths],
               'local')

    print('\nProvider batches')
    path = provider_io.BATCH_ROOT / 'leaderboard_batch' / 'batch_ids.json'
    clients = {}
    for model, batch_id in json.loads(path.read_text()).items():
        provider = leaderboard_direct.MODELS[model].provider
        env = leaderboard_direct.ENDPOINTS[provider][1]
        if not os.environ.get(env):
            print(f'{model}: unverified ({env} missing)')
            continue
        try:
            if provider not in clients:
                clients[provider] = leaderboard_direct.make_client(provider)
            state, terminal, rows, error = provider_io.fetch_results(
                clients[provider], provider, batch_id)
            if not terminal:
                print(f'{model} [{state}]: still in progress')
                continue
            report(model, expected, [provider_io.normalize_result(provider, row) for row in rows],
                   state)
            if error:
                print('  Provider reported a batch-level error')
        except Exception as exc:
            print(f'{model}: unverified ({type(exc).__name__}, '
                  f'HTTP status {getattr(exc, "status_code", None)})')


if __name__ == '__main__':
    main()
