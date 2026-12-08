"""Compare online and reused PRISM300 results on the published TILT scale."""

import argparse
from model_calling.paths import BATCH_ROOT
import json
from pathlib import Path

import numpy as np
from tilt.index import to_index, weighted_composite

from model_calling import leaderboard_direct
from analysis.gpt_models import analyze_scores as analysis


REUSE = ('claude-opus-5-5', 'gpt-6.2-astra', 'gpt-6.2-sol')
COLLECTION = analysis.experiment.COLLECTION
LEGACY = BATCH_ROOT / 'temporal' / COLLECTION
REFERENCE = leaderboard_direct.ROOT / 'tilt' / 'tilt_reference.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=leaderboard_direct.MODELS, required=True)
    parser.add_argument('--output', type=Path, default=leaderboard_direct.DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if len(set(args.models)) != len(args.models):
        parser.error('--models must be unique')

    manifest = json.loads((LEGACY / 'manifest_gpt6_extension.json').read_text())
    manifest['models'] = list(REUSE)
    questions = {q['id']: q['query'] for q in manifest['questions']}
    rows, _ = analysis.load_local(manifest, LEGACY)
    valid, _, _ = analysis.eligible(rows, manifest)
    for model in args.models:
        directory = args.output / model
        saved = json.loads((directory / 'manifest.json').read_text())
        requests = saved['requests']
        prompts = {
            key: body['contents'][0]['parts'][0]['text'] if saved['provider'] == 'gemini'
            else body['messages'][0]['content'] for key, body in requests.items()
        }
        if saved['model'] != model or prompts != questions:
            raise ValueError(f'{model}: saved requests differ from the historical PRISM300 prompts')
        answers = json.loads((directory / 'scored_results.json').read_text())
        if set(answers) != questions.keys():
            raise ValueError(f'{model}: score all 300 records before computing TILT')
        online_manifest = {**manifest, 'models': [model], 'run_id': directory.resolve().parent.name}
        online_rows = [{'model': model, 'question_id': q, 'data': data}
                       for q, data in answers.items()]
        online_valid, _, _ = analysis.eligible(online_rows, online_manifest)
        valid.update(online_valid)

    reference = json.loads(REFERENCE.read_text())
    weights = reference['score_weights']
    dimensions = list(weights)
    models = [*REUSE, *args.models]
    cube, ids = analysis.matched_cube(valid, models, dimensions)
    center = np.array([reference['dimension_reference'][key]['mean'] for key in dimensions])
    spread = np.array([reference['dimension_reference'][key]['population_sd'] for key in dimensions])
    composite = weighted_composite(cube, center, spread, list(weights.values()))
    scores = to_index(composite, reference['composite_mean'], reference['composite_population_sd'])
    draws = analysis.bootstrap_means(scores, reference['bootstrap_resamples'],
                                     np.random.default_rng(reference['bootstrap_seed']))
    low, high = np.quantile(draws, [.025, .975], axis=0)
    means = cube.mean(axis=0)
    destination = args.output / 'tilt_scores.csv'
    analysis.write_csv(destination, [
        dict(model=model, n_questions=len(ids), tilt_score=scores[:, i].mean(),
             ci95_low=low[i], ci95_high=high[i], **dict(zip(dimensions, means[i])))
        for i, model in enumerate(models)
    ])
    leaderboard_direct.scoring.save_json(args.output / 'tilt_cohort.json', {
        'models': models, 'question_ids': ids, 'reference': str(REFERENCE),
    })
    print(f'{len(models)} models on {len(ids)} matched prompts written to {destination}')


if __name__ == '__main__':
    main()
