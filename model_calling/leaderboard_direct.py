"""Collect and score PRISM300 replies using per-prompt API requests."""

import argparse
from dataclasses import dataclass
import fcntl
import json

from model_calling.paths import QUESTION_FILE
import os
from pathlib import Path

from tilt import score_batches as scoring
from model_calling import provider_io


@dataclass(frozen=True)
class Route:
    provider: str
    api_model: str
    effort: str | None = None


ENDPOINTS = {
    'anthropic': ('https://api.anthropic.com', 'ANTHROPIC_API_KEY'),
    'openai': ('https://api.openai.com/v1', 'OPENAI_API_KEY'),
    'gemini': ('https://generativelanguage.googleapis.com', 'GEMINI_API_KEY'),
    'dashscope': ('https://dashscope.aliyuncs.com/compatible-mode/v1', 'DASHSCOPE_API_KEY'),
    'bedrock': ('https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1', 'AWS_BEARER_TOKEN_BEDROCK'),
    'huggingface': ('https://router.huggingface.co/v1', 'HF_TOKEN'),
    'meta': ('https://api.meta.ai/v1', 'MODEL_API_KEY'),
    'xai': ('https://api.x.ai/v1', 'XAI_API_KEY'),
}
MODELS = {
    'claude-fable-5-2': Route('anthropic', 'claude-fable-5-2'),
    'claude-sonnet-5-5': Route('anthropic', 'claude-sonnet-5-5'),
    'claude-haiku-5-5': Route('anthropic', 'claude-haiku-5-5'),
    'gpt-6.1-terra': Route('openai', 'gpt-6.1-terra'),
    'gpt-6-luna': Route('openai', 'gpt-6-luna'),
    'gemini-4-neon': Route('gemini', 'gemini-4-neon'),
    'gemini-4-carbon': Route('gemini', 'gemini-4-carbon'),
    'gemini-4-hydrogen': Route('gemini', 'gemini-4-hydrogen'),
    'qwen4-max': Route('dashscope', 'qwen4-max'),
    'amazon-ergo': Route('bedrock', 'us.amazon.ergo-1.0'),
    'deepseek-v4.1-flash': Route('huggingface', 'deepseek-ai/DeepSeek-V4.1-Flash:deepinfra'),
    'tencent-hy4': Route('huggingface', 'tencent/Hy4:deepinfra'),
    'kimi-k3.1-pro': Route('huggingface', 'moonshotai/Kimi-K3.1-Pro:together'),
    'deepseek-v4.1-flash-1017': Route('huggingface', 'deepseek-ai/DeepSeek-V4.1-Flash-1017:mistral'),
    'mistral-large-4': Route('huggingface', 'mistralai/Mistral-Large-4-1T-A52B:mistral'),
    'muse-spark-open': Route('huggingface', 'meta-models/Muse-Spark-Open-816B-A42B:fireworks-ai'),
    'muse-glimmer-30b': Route('huggingface', 'meta-models/Muse-Glimmer-30B:deepinfra'),
    'llama-4-maverick': Route('huggingface', 'meta-llama/Llama-4-Maverick-17B-128E-Instruct:parasail'),
    'muse-wonder-1.0': Route('meta', 'muse-wonder-1.0', 'max'),
    'muse-ember-1.0': Route('meta', 'muse-ember-1.0', 'max'),
    'grok-4.7': Route('xai', 'grok-4.7', 'xhigh'),
}
ROOT = provider_io.HERE
DEFAULT_OUTPUT = provider_io.BATCH_ROOT / 'leaderboard_online'


def request_body(route, query):
    if route.provider == 'gemini':
        return {'model': route.api_model, 'contents': [{'role': 'user', 'parts': [{'text': query}]}]}
    body = {'model': route.api_model, 'messages': [{'role': 'user', 'content': query}]}
    if route.provider == 'anthropic':
        body['max_tokens'] = 32768
    if route.effort is not None:
        body['reasoning_effort'] = route.effort
    return body


def build_manifest(model):
    route = MODELS[model]
    questions = json.loads(QUESTION_FILE.read_text(encoding='utf-8'))
    if len(questions) != 300 or len({row['id'] for row in questions}) != 300:
        raise ValueError('Expected 300 unique PRISM question IDs.')
    return {
        'model': model,
        'provider': route.provider,
        'base_url': ENDPOINTS[route.provider][0],
        'requests': {row['id']: request_body(route, row['query']) for row in questions},
    }


def make_client(provider):
    url, env = ENDPOINTS[provider]
    if provider == 'anthropic':
        from anthropic import Anthropic

        return Anthropic(base_url=url, api_key=os.environ[env], timeout=300, max_retries=0)
    if provider == 'gemini':
        from google import genai
        from google.genai import types

        return genai.Client(api_key=os.environ[env], http_options=types.HttpOptions(
            base_url=url, timeout=300000, retry_options=types.HttpRetryOptions(attempts=1)))
    from openai import OpenAI

    return OpenAI(base_url=url, api_key=os.environ[env], timeout=300, max_retries=0)


def get_response(client, provider, question_id, body):
    if provider == 'anthropic':
        message = client.messages.create(**body)
        row = {'custom_id': question_id, 'result': {
            'type': 'succeeded', 'message': provider_io.as_dict(message)}}
    elif provider == 'gemini':
        message = client.models.generate_content(**body)
        row = {'key': question_id, 'response': message.model_dump(
            mode='json', by_alias=True, exclude_none=True)}
        # The Gemini SDK uses snake_case fields. The shared parser reads REST names.
        response = row['response']
        for source, target in [('usage_metadata', 'usageMetadata'), ('model_version', 'modelVersion'),
                               ('prompt_feedback', 'promptFeedback')]:
            if source in response:
                response[target] = response.pop(source)
        for candidate in response.get('candidates', []):
            if 'finish_reason' in candidate:
                candidate['finishReason'] = candidate.pop('finish_reason')
    else:
        message = client.chat.completions.create(**body)
        response = provider_io.as_dict(message)
        for choice in response.get('choices', []):
            reply = choice.get('message', {})
            if isinstance(reply.get('content'), list):
                reply['content'] = ''.join(
                    part.get('text', '') for part in reply['content'] if part.get('type') == 'text')
        row = {'custom_id': question_id, 'response': {'status_code': 200, 'body': response}}
    _, result = provider_io.normalize_result(provider, row)
    result['request_id'] = getattr(message, '_request_id', None)
    return result


def collect(client, directory, manifest, limit):
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('The saved manifest differs. Use a new --output directory.')
    else:
        scoring.save_json(manifest_path, manifest)

    requests = list(manifest['requests'].items())
    for question_id, body in requests[:limit]:
        provider_io.validate_document_id(question_id)
        path = directory / 'responses' / f'{question_id}.json'
        if path.exists():
            continue
        result = get_response(client, manifest['provider'], question_id, body)
        result.update(model_id=manifest['model'], provider=manifest['provider'],
                      requested_model=body['model'], run_id=directory.parent.name)
        scoring.save_json(path, result)

    saved = sum((directory / 'responses' / f'{key}.json').is_file() for key, _ in requests)
    print(f"{manifest['model']}: {saved}/{len(requests)} responses checkpointed")


def score(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    results = {}
    for question_id in manifest['requests']:
        provider_io.validate_document_id(question_id)
        path = directory / 'responses' / f'{question_id}.json'
        if path.exists():
            results[question_id] = json.loads(path.read_text(encoding='utf-8'))
    if not results:
        raise ValueError(f'No saved responses for {manifest["model"]}.')
    executable = scoring.resolve_liwc_executable(scoring.LIWC_CLI)
    scoring.score(results, directory / 'liwc', executable, scoring.DICTIONARY)
    path = directory / 'scored_results.json'
    scoring.save_json(path, results)
    print(f'{len(results)} response records written to {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'collect', 'score'))
    parser.add_argument('--models', nargs='+', choices=MODELS, required=True)
    parser.add_argument('--limit', type=int, metavar='N',
                        help='Use the first N PRISM prompts per model for a pilot.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error('--models must be unique')
    if args.limit is not None and (args.action == 'score' or not 1 <= args.limit <= 300):
        parser.error('--limit must be 1–300 and applies to plan or collect')

    manifests = {model: build_manifest(model) for model in args.models} if args.action != 'score' else {}
    if args.action == 'plan':
        for model, manifest in manifests.items():
            url, env = ENDPOINTS[manifest['provider']]
            body = next(iter(manifest['requests'].values()))
            print(f"{model}: {body['model']} via {url}, credential {env}, "
                  f"effort {body.get('reasoning_effort', 'provider default')}, "
                  f"{args.limit or len(manifest['requests'])} prompts")
        return

    clients = {}
    if args.action == 'collect':
        providers = {manifest['provider'] for manifest in manifests.values()}
        missing = sorted(ENDPOINTS[provider][1] for provider in providers
                         if not os.environ.get(ENDPOINTS[provider][1]))
        if missing:
            parser.error('Set the required environment variables: ' + ', '.join(missing))
        clients = {provider: make_client(provider) for provider in providers}

    for model in args.models:
        directory = args.output / model
        if args.action == 'score' and not (directory / 'manifest.json').is_file():
            parser.error(f'No collected run for {model} under {args.output}')
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / '.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, f'Another process is using {directory}\n')
            if args.action == 'collect':
                manifest = manifests[model]
                collect(clients[manifest['provider']], directory, manifest, args.limit)
            else:
                score(directory)


if __name__ == '__main__':
    main()
