"""Compare targeted LIWC scores with baseline using paired PRISM responses."""

# Support direct execution from any working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
from model_calling.paths import OUTPUT_ROOT
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics

from tilt.score_batches import FIREBASE_LIWC_CATEGORIES
from tilt.snapshots import fetch_snapshot
from model_calling import dimension_batches as experiment
from model_calling import provider_io as io
from analysis.export_overleaf_figures import export_figures
from tilt.score_batches import digest, save_json

LABELS = dict(zip(FIREBASE_LIWC_CATEGORIES, ('Affiliation', 'We', 'Social referents',
    'Positive emotion', 'Communication', 'Politeness', 'Prosocial behavior')))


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
    fig, axes = plt.subplots(2, 4, figsize=(19, 10))
    for dimension, ax in zip(manifest['conditions'], axes.flat):
        labels = []
        for i, model in enumerate(models):
            row = lookup[dimension, model]
            labels.append(model)
            series = [('baseline', -.12, '#677788'), ('enhanced', .12, '#d66b35')]
            for condition, offset, color in series:
                stats = row[condition]
                if stats['mean'] is not None:
                    ax.errorbar(i + offset, stats['mean'], yerr=stats['ci_error'], fmt='o', capsize=4,
                                color=color, label=condition.capitalize() if i == 0 else None)
                else:
                    ax.text(i, .5, 'Pending', transform=ax.get_xaxis_transform(), ha='center', fontsize=9)
        ax.set_xticks(range(len(models)), labels, rotation=25, ha='right', fontsize=9)
        ax.set_xlim(-.5, len(models) - .5)
        ax.set_title(LABELS.get(dimension, dimension))
        ax.set_ylabel('Mean LIWC percentage')
        ax.grid(axis='y', alpha=.2)
    axes.flat[-1].axis('off')
    from matplotlib.lines import Line2D
    axes.flat[-1].legend(handles=[Line2D([], [], color=c, marker='o', linestyle='', label=l)
            for l, c in [('Baseline', '#677788'), ('Enhanced', '#d66b35')]], loc='center')
    fig.suptitle('Baseline and targeted instruction', fontsize=17)
    fig.text(.025, .015, '95% CI = mean ± 1.96 × sample SD / √n. Matched questions within each model and dimension; '
             'panel scales vary. CI unavailable for n < 2.', fontsize=10)
    fig.tight_layout(rect=(0, .055, 1, .95))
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
    percentages = np.concatenate([matrices[c].ravel() for c in ('baseline', 'enhanced')])
    finite = percentages[np.isfinite(percentages)]
    percentage_max = max(float(finite.max()), .01) if finite.size else 1
    for condition, title in [('baseline', 'Baseline LIWC percentages'),
                             ('enhanced', 'Enhanced LIWC percentages')]:
        matrix = matrices[condition]
        palette = plt.get_cmap('YlGnBu').copy()
        palette.set_bad('#edf0f3')
        fig, ax = plt.subplots(figsize=(15, max(4.5, len(models) * .85 + 2.5)))
        fig.patch.set_facecolor('#fafbfd')
        im = ax.imshow(np.ma.masked_invalid(matrix), aspect='auto', cmap=palette,
                       vmin=0, vmax=percentage_max)
        ax.set_xticks(range(len(dimensions)), [LABELS.get(d, d) for d in dimensions],
                      rotation=22, ha='right')
        ax.set_yticks(range(len(models)), models)
        ax.set_title(title, fontsize=17, pad=20)
        for i, model in enumerate(models):
            for j, dimension in enumerate(dimensions):
                value = matrix[i, j]
                stats = lookup[dimension, model][condition]
                if not np.isfinite(value):
                    label = 'Pending'
                elif stats['ci_lower'] is None:
                    label = f'{value:.2f}%\nCI unavailable'
                else:
                    label = f'{value:.2f}%\n[{stats["ci_lower"]:.2f}, {stats["ci_upper"]:.2f}]'
                rgba = im.cmap(im.norm(value)) if np.isfinite(value) else (1, 1, 1, 1)
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                ax.text(j, i, label, ha='center', va='center', fontsize=10,
                        color='white' if luminance < .48 else '#243244')
        ax.set_xticks(np.arange(-.5, len(dimensions), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(which='both', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.colorbar(im, ax=ax, shrink=.8, label='Mean percentage of words')
        fig.text(.025, .025, 'Matched questions within each model and dimension. Baseline/enhanced share a color scale. '
                 'Cells show mean % and [95% CI lower, upper] in percent.', fontsize=9)
        fig.tight_layout(rect=(0, .09, 1, 1))
        filename = f'heatmap_{condition}'
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'{filename}.{extension}', dpi=220, bbox_inches='tight')
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=experiment.RUN_ID, help='Enhanced experiment run')
    parser.add_argument('--baseline-run-id', default=io.RUN_ID)
    parser.add_argument('--baseline-collection', default=None, help='Defaults to the experiment manifest baseline')
    parser.add_argument('--refresh', action='store_true', help='Read Firebase again as uploads finish')
    parser.add_argument('--include-truncated', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    io.validate_document_id(args.run_id)
    manifest = json.loads((experiment.ROOT / args.run_id / 'manifest.json').read_text())
    collection = args.baseline_collection or manifest['baseline_collection']
    output = args.output_dir or OUTPUT_ROOT / 'dimensions' / args.run_id
    output.mkdir(parents=True, exist_ok=True)
    questions = {m: list(manifest['questions']) for m in manifest['models']}
    sources = {'baseline': (collection, args.baseline_run_id),
               **{d: (c['collection'], manifest['run_id']) for d, c in manifest['conditions'].items()}}
    snapshots, cache_paths = {}, {}
    db = None
    for name, (collection, run) in sources.items():
        io.validate_document_id(collection)
        io.validate_document_id(run)
        cache = output / f'snapshot_{name}_{digest([collection, run, questions])[:16]}.json'
        if cache.exists() and not args.refresh:
            saved = json.loads(cache.read_text())
        else:
            if db is None:
                db = io.connect_firestore()
            print(f'Reading {collection}/{run}: {sum(map(len, questions.values()))} document paths (no writes)')
            saved = dict(project=db.project, collection=collection, run_id=run,
                fetched_at=datetime.now(timezone.utc).isoformat(),
                rows=fetch_snapshot(db, collection, run, questions))
            save_json(cache, saved)
        snapshots[name] = saved['rows']
        cache_paths[name] = str(cache)
    summaries, pairs = summarize(snapshots, manifest, args.baseline_run_id, args.include_truncated)
    save_json(output / 'analysis_report.json', dict(summaries=summaries, snapshots=cache_paths,
        baseline_run_id=args.baseline_run_id, experiment_run_id=manifest['run_id'],
        include_truncated=args.include_truncated, ci_method='mean ± 1.96 * sample SD / sqrt(n)',
        notes=['Each model/dimension uses its own matched question cohort.',
               'Baseline means can change as enhanced responses arrive.',
               'Intervals are pointwise, without adjustment for the 21 comparisons.',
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
        value = f'{stats["mean"]:+.3f} pp' if stats['mean'] is not None else 'pending'
        print(f'{row["dimension"]}/{row["model"]}: n={stats["n"]}, change={value}')
    print(f'Saved figures and tables: {output.resolve()}')


if __name__ == '__main__':
    main()
