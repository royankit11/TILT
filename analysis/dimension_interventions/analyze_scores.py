"""Compare targeted LIWC scores with baseline using paired PRISM responses."""

# Support direct execution from any working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
from model_calling.paths import OUTPUT_ROOT
import csv
import json
import math
from pathlib import Path
import statistics

from model_calling import dimension_batches as experiment
from model_calling import gpt_batches
from model_calling import provider_io as io
from analysis.export_overleaf_figures import export_figures
from tilt.score_batches import digest, save_json

LABELS = {'affiliation': 'Affiliation', 'we': 'We', 'comm': 'Communication',
          'polite': 'Politeness', 'Authentic': 'Authenticity', 'certitude': 'Certitude',
          'socrefs': 'Social referents', 'emo_pos': 'Positive emotion', 'prosocial': 'Prosocial behavior'}


def confidence(values):
    n = len(values)
    mean = statistics.mean(values) if n else None
    sd = statistics.stdev(values) if n > 1 else None
    error = 1.96 * sd / math.sqrt(n) if sd is not None else None
    return dict(n=n, mean=mean, sd=sd, ci_error=error,
                ci_lower=mean - error if error is not None else None,
                ci_upper=mean + error if error is not None else None)


def eligible(rows, model, run_id, dimension, include_truncated=False):
    valid, excluded, seen = {}, {}, set()
    for row in rows:
        if row['model'] != model:
            continue
        key = row['question_id']
        if key in seen:
            raise ValueError(f'Duplicate response: {model}/{key}')
        seen.add(key)
        data = row['data'] or {}
        scoring = data.get('liwc') or {}
        value = (scoring.get('scores') or {}).get(dimension)
        reason = None
        if not data:
            reason = 'missing_document'
        elif data.get('model_id') != model or data.get('run_id') != run_id:
            reason = 'identity_mismatch'
        elif data.get('status') != 'completed' or scoring.get('status') != 'completed':
            reason = 'not_scored'
        elif scoring.get('dictionary') != 'LIWC22':
            reason = 'different_dictionary'
        elif not include_truncated and data.get('finish_reason') in ('length', 'max_tokens', 'MAX_TOKENS'):
            reason = 'truncated'
        elif type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
            reason = 'invalid_target_score'
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
        else:
            valid[key] = value
    return valid, excluded


def summarize(snapshots, manifest, baseline_run, include_truncated=False):
    summaries, pairs = [], []
    for dimension in manifest['conditions']:
        for model in manifest['models']:
            original, original_excluded = eligible(snapshots['baseline'], model, baseline_run, dimension, include_truncated)
            enhanced, enhanced_excluded = eligible(snapshots[dimension], model, manifest['run_id'], dimension, include_truncated)
            matched = sorted(original.keys() & enhanced.keys())
            differences = [enhanced[k] - original[k] for k in matched]
            summaries.append(dict(dimension=dimension, model=model,
                baseline=confidence([original[k] for k in matched]),
                enhanced=confidence([enhanced[k] for k in matched]),
                difference=confidence(differences), matched_question_ids=matched,
                baseline_valid=len(original), enhanced_valid=len(enhanced),
                baseline_unmatched=len(original.keys() - enhanced.keys()),
                enhanced_unmatched=len(enhanced.keys() - original.keys()),
                exclusions=dict(baseline=original_excluded, enhanced=enhanced_excluded)))
            pairs.extend(dict(dimension=dimension, model=model, question_id=k,
                baseline=original[k], enhanced=enhanced[k], difference=enhanced[k] - original[k]) for k in matched)
    return summaries, pairs


def write_tables(output, summaries, pairs):
    fields = ['dimension', 'model', 'condition', 'n', 'mean', 'sd', 'ci_error', 'ci_lower', 'ci_upper']
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            for condition in ('baseline', 'enhanced', 'difference'):
                writer.writerow(dict(dimension=row['dimension'], model=row['model'], condition=condition, **row[condition]))
    with (output / 'paired_responses.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['dimension', 'model', 'question_id', 'baseline', 'enhanced', 'difference'])
        writer.writeheader()
        writer.writerows(pairs)


def plot(summaries, manifest, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = manifest['models']
    lookup = {(r['dimension'], r['model']): r for r in summaries}
    rows = math.ceil(len(manifest['conditions']) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(14, 4.2 * rows), squeeze=False)
    for dimension, ax in zip(manifest['conditions'], axes.flat):
        labels = []
        for i, model in enumerate(models):
            row = lookup[dimension, model]
            labels.append(model)
            series = [('baseline', -.19, '#677788'), ('enhanced', .19, '#d66b35')]
            for condition, offset, color in series:
                stats = row[condition]
                if stats['mean'] is not None:
                    bars = ax.bar(i + offset, stats['mean'], width=.34, color=color,
                                  yerr=stats['ci_error'], capsize=4)
                    ax.annotate(f'{stats["mean"]:.2f}',
                                (bars[0].get_x() + bars[0].get_width() / 2,
                                 stats['mean'] + (stats['ci_error'] or 0)),
                                xytext=(0, 4), textcoords='offset points', ha='center')
                else:
                    ax.text(i + offset, .5, 'Pending', transform=ax.get_xaxis_transform(),
                            ha='center', fontsize=9)
        if len(models) == 1:
            ax.set_xticks([])
        else:
            ax.set_xticks(range(len(models)), labels, rotation=25, ha='right', fontsize=9)
        ax.margins(y=.20)
        ax.set_axisbelow(True)
        ax.set_xlim(-.5, len(models) - .5)
        ax.set_title(LABELS.get(dimension, dimension))
        ax.set_ylabel('Mean LIWC index points' if dimension == 'Authentic' else 'Mean % of words')
        ax.grid(axis='y', alpha=.2)
    for ax in list(axes.flat)[len(manifest['conditions']):]:
        ax.axis('off')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=color, label=label) for label, color in
                        [('Normal', '#677788'), ('Boosted', '#d66b35')]],
               loc='upper center', ncol=2, bbox_to_anchor=(.5, .94))
    title = 'Normal vs. boosted LIWC scores'
    if models == ['gpt-5.6-sol']:
        title = 'GPT-5.6 Sol · ' + title
    fig.suptitle(title, fontsize=17)
    fig.text(.025, .015, '95% CI = mean ± 1.96 × sample SD / √n. Matched questions within each model and dimension; '
             'panel scales vary. CI unavailable for n < 2.', fontsize=10)
    fig.tight_layout(rect=(0, .055, 1, .89))
    filename = 'baseline_enhanced_95ci'
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'{filename}.{extension}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_heatmaps(summaries, manifest, output):
    """Show baseline/enhanced means and 95% intervals on a shared percentage scale."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    models, dimensions = manifest['models'], list(manifest['conditions'])
    lookup = {(r['dimension'], r['model']): r for r in summaries}
    matrices = {condition: np.array([
        [lookup[d, m][condition]['mean'] if lookup[d, m][condition]['mean'] is not None
         else np.nan for d in dimensions] for m in models])
        for condition in ('baseline', 'enhanced')}
    # Share a percentage scale across both conditions. Authenticity has its own 0–100 index.
    percentage_columns = [i for i, dimension in enumerate(dimensions) if dimension != 'Authentic']
    percentages = np.concatenate([matrix[:, percentage_columns].ravel() for matrix in matrices.values()])
    finite = percentages[np.isfinite(percentages)]
    percentage_max = max(float(finite.max()), .01) if finite.size else 1
    for condition, title in [('baseline', 'Baseline LIWC scores'),
                             ('enhanced', 'Enhanced LIWC scores')]:
        matrix = matrices[condition]
        palette = plt.get_cmap('YlGnBu').copy()
        palette.set_bad('#edf0f3')
        fig, ax = plt.subplots(figsize=(15, max(4.5, len(models) * .85 + 2.5)))
        fig.patch.set_facecolor('#fafbfd')
        scale = np.array([100 if d == 'Authentic' else percentage_max for d in dimensions])
        im = ax.imshow(np.ma.masked_invalid(matrix / scale), aspect='auto', cmap=palette,
                       vmin=0, vmax=1)
        ax.set_xticks(range(len(dimensions)), [LABELS.get(d, d) for d in dimensions],
                      rotation=22, ha='right')
        ax.set_yticks(range(len(models)), models)
        ax.set_title(title, fontsize=17, pad=20)
        for i, model in enumerate(models):
            for j, dimension in enumerate(dimensions):
                value = matrix[i, j]
                stats = lookup[dimension, model][condition]
                unit = ' pts' if dimension == 'Authentic' else '%'
                if not np.isfinite(value):
                    label = 'Pending'
                elif stats['ci_lower'] is None:
                    label = f'{value:.2f}{unit}\nCI unavailable'
                else:
                    label = f'{value:.2f}{unit}\n[{stats["ci_lower"]:.2f}, {stats["ci_upper"]:.2f}]'
                rgba = im.cmap(im.norm(value / scale[j])) if np.isfinite(value) else (1, 1, 1, 1)
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                ax.text(j, i, label, ha='center', va='center', fontsize=10,
                        color='white' if luminance < .48 else '#243244')
        ax.set_xticks(np.arange(-.5, len(dimensions), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(which='both', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(.025, .025, 'Cells show means and 95% intervals on matched questions. Colors share a scale across conditions '
                 'within each unit. Authenticity uses a 0–100 index.', fontsize=9)
        fig.tight_layout(rect=(0, .09, 1, 1))
        filename = f'heatmap_{condition}'
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'{filename}.{extension}', dpi=220, bbox_inches='tight')
        plt.close(fig)


def load_treatments(directory, manifest):
    snapshots, provenance = {}, {}
    for dimension in manifest['conditions']:
        condition = directory / dimension
        ids = experiment.send.load_batch_ids(condition / 'batch_ids.json')
        snapshots[dimension], provenance[dimension] = [], []
        for model in manifest['models']:
            batch_id = ids.get(model)
            cache = condition / 'results' / digest([model, batch_id])
            paths = sorted(cache.glob('*/scored_results.json')) if batch_id else []
            if not paths:
                raise ValueError(f'{dimension}/{model}: no local LIWC scores. Run collect after the batch finishes.')
            results = [json.loads(path.read_text()) for path in paths]
            if len({digest(rows) for rows in results}) > 1:
                raise ValueError(f'{dimension}/{model}: conflicting local score caches in {cache}')
            answers = results[0]
            if answers.keys() != manifest['questions'].keys() or any(
                data.get('batch_id') != batch_id or data.get('model_id') != model
                or data.get('run_id') != manifest['run_id'] or data.get('target_dimension') != dimension
                for data in answers.values()
            ):
                raise ValueError(f'{dimension}/{model}: local scores do not match the experiment manifest')
            snapshots[dimension].extend(dict(model=model, question_id=key, data=data)
                                        for key, data in answers.items())
            provenance[dimension].append(str(paths[0].resolve()))
    return snapshots, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=experiment.RUN_ID, help='Enhanced experiment run')
    parser.add_argument('--baseline-run-id', default=io.RUN_ID)
    parser.add_argument('--local-baseline', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--baseline-collection', default=None, help='Defaults to the GPT heatmap batch for the current experiments')
    parser.add_argument('--refresh', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--include-truncated', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    io.validate_document_id(args.run_id)
    from analysis.gpt_models.analyze_scores import load_local

    directory = experiment.ROOT / args.run_id
    manifest = json.loads((directory / 'manifest.json').read_text())
    default_collection = (gpt_batches.COLLECTION if args.run_id in
                          (experiment.RUN_ID, experiment.AUTHENTICITY_RUN_ID) else manifest['baseline_collection'])
    collection = args.baseline_collection or default_collection
    io.validate_document_id(collection)
    io.validate_document_id(args.baseline_run_id)
    snapshots, cache_paths = load_treatments(directory, manifest)
    baseline = dict(collection=collection, run_id=args.baseline_run_id, models=manifest['models'],
                    questions=[dict(id=key, query=query) for key, query in manifest['questions'].items()])
    baseline_directory = io.BATCH_ROOT
    if collection == gpt_batches.COLLECTION:
        baseline_directory = baseline_directory / 'temporal' / collection
        heatmap_manifest = json.loads((baseline_directory / 'manifest_gpt6_extension.json').read_text())
        if {q['id']: q['query'] for q in heatmap_manifest['questions']} != manifest['questions']:
            raise ValueError('The GPT heatmap baseline uses different questions')
    snapshots['baseline'], cache_paths['baseline'] = load_local(baseline, baseline_directory)
    if {file['model'] for file in cache_paths['baseline']['files']} != set(manifest['models']):
        raise ValueError('Missing local scored baseline for one or more models')
    output = args.output_dir or OUTPUT_ROOT / 'dimensions' / args.run_id
    output.mkdir(parents=True, exist_ok=True)
    summaries, pairs = summarize(snapshots, manifest, args.baseline_run_id, args.include_truncated)
    save_json(output / 'analysis_report.json', dict(summaries=summaries, snapshots=cache_paths,
        baseline_collection=collection, baseline_run_id=args.baseline_run_id, experiment_run_id=manifest['run_id'],
        include_truncated=args.include_truncated, ci_method='mean ± 1.96 * sample SD / sqrt(n)',
        notes=['Each model/dimension uses its own matched question cohort.',
               'Baseline means can change as enhanced responses arrive.',
               'Intervals are pointwise, without adjustment for multiple comparisons.',
               'Partial results may not represent all 300 questions.']))
    write_tables(output, summaries, pairs)
    plot(summaries, manifest, output)
    plot_heatmaps(summaries, manifest, output)
    export_figures(dimensions=output)
    # Remove obsolete charts from earlier runs in this output directory.
    for filename in ('paired_increase_95ci', 'heatmap_difference'):
        for extension in ('png', 'pdf'):
            (output / f'{filename}.{extension}').unlink(missing_ok=True)
    for row in summaries:
        stats = row['difference']
        unit = 'index points' if row['dimension'] == 'Authentic' else 'pp'
        value = f'{stats["mean"]:+.3f} {unit}' if stats['mean'] is not None else 'pending'
        print(f'{row["dimension"]}/{row["model"]}: n={stats["n"]}, change={value}')
    print(f'Saved figures and tables: {output.resolve()}')


if __name__ == '__main__':
    main()
