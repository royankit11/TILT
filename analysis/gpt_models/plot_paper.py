"""Render the nine-model ICML figures from the local PRISM300 score cache."""
import argparse
from datetime import date
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
from tilt.index import TILT_WEIGHTS, normalize_dimensions, score_tilt

from model_calling.paths import BATCH_ROOT, OUTPUT_ROOT
from analysis.gpt_models import analyze_scores as analysis

MODELS = (
    'gpt-3.5-turbo', 'gpt-4', 'gpt-4o', 'gpt-5.1', 'gpt-5.4',
    'gpt-5.6-sol', 'gpt-6-astra', 'gpt-6.2-astra', 'gpt-6.2-sol',
)
COLLECTION = analysis.experiment.COLLECTION
ROOT = analysis.io.HERE
SOURCE = OUTPUT_ROOT / 'temporal' / COLLECTION / 'run1_gpt6_extension'
OUTPUT = SOURCE.parent / 'icml_gpt_nine'
INK = '#182732'
BLUE = '#145a75'

PAPER_STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
    'axes.labelcolor': INK, 'axes.edgecolor': '#71848e', 'axes.linewidth': .65,
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'pdf.fonttype': 42,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
}

def save(fig, directory, name):
    for ext in ('pdf', 'png'):
        fig.savefig(directory / f'{name}.{ext}', dpi=300)
    plt.close(fig)


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dce5e9', linewidth=.55)
    ax.tick_params(length=2.5, width=.6, color='#71848e')
    ax.yaxis.set_major_locator(MaxNLocator(5))


def fill_gradient(ax, x, low, high):
    # Adjacent opaque strips produce a vector gradient with fixed CI endpoints.
    stops = np.linspace(0, 1, 65)
    gradient = LinearSegmentedColormap.from_list('interval', ['#eaf3f6', '#a6ccda', '#eaf3f6'])
    for start, end in zip(stops[:-1], stops[1:]):
        ax.fill_between(x, low + start * (high - low), low + end * (high - low),
                        color=gradient((start + end) / 2), edgecolor='face', linewidth=.32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    output = parser.parse_args().output
    manifest_path = BATCH_ROOT / 'temporal' / COLLECTION / 'manifest_gpt6_extension.json'
    manifest = json.loads(manifest_path.read_text())
    if set(MODELS) - set(manifest['models']):
        raise ValueError('The source manifest must contain all nine GPT models.')
    manifest = {**manifest, 'models': list(MODELS)}
    rows, _ = analysis.load_local(manifest, manifest_path.parent)
    valid, _, _ = analysis.eligible(rows, manifest)
    dimensions = tuple(TILT_WEIGHTS)
    cube, ids = analysis.matched_cube(valid, MODELS, dimensions)
    bootstrap_resamples, bootstrap_seed = 3000, 20261013
    releases = json.loads(Path(__file__).with_name('model_releases.json').read_text())['models']
    labels = [releases[model]['label'] for model in MODELS]
    dates = [date.fromisoformat(releases[model]['date']) for model in MODELS]
    ticks = [f'{label}\n{released:%b %Y}' for label, released in zip(labels, dates)]

    means = cube.mean(axis=0)
    center = means.mean(axis=0)
    spread = means.std(axis=0)
    maxima = means.max(axis=0)
    upper = 1.5 * maxima
    sensitivity_upper = center + 3 * spread
    reference = {
        'method': 'fixed_reference_linear',
        'reference_unit': 'model_mean',
        'models': MODELS, 'question_ids': ids, 'bootstrap_resamples': bootstrap_resamples,
        'bootstrap_seed': bootstrap_seed, 'score_weights': TILT_WEIGHTS,
        'dimension_reference': {
            key: dict(mean=center[i], population_sd=spread[i], maximum=maxima[i],
                      upper_benchmark=upper[i], sensitivity_upper_benchmark=sensitivity_upper[i])
            for i, key in enumerate(dimensions)
        },
    }
    scores = score_tilt(cube, reference)
    sensitivity = score_tilt(cube, reference, benchmark='sensitivity_upper_benchmark')
    boot = analysis.bootstrap_means(scores, bootstrap_resamples, np.random.default_rng(bootstrap_seed))
    low, high = np.quantile(boot, [.025, .975], axis=0)
    sensitivity_boot = analysis.bootstrap_means(sensitivity, bootstrap_resamples,
                                                np.random.default_rng(bootstrap_seed))
    sensitivity_low, sensitivity_high = np.quantile(sensitivity_boot, [.025, .975], axis=0)
    estimates = scores.mean(axis=0)
    x = np.arange(len(MODELS))
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(PAPER_STYLE)
    fig, ax = plt.subplots(figsize=(6.8, 3.0), layout='constrained')
    style_axis(ax)
    fill_gradient(ax, x, low, high)
    ax.plot(x, estimates, color=BLUE, linewidth=1.65, marker='o', markersize=4.4,
            markeredgecolor='white', markeredgewidth=.55)
    ax.set_xticks(x, ticks, fontsize=7)
    ax.set(xlabel='GPT Model', ylabel='TILT Score', xlim=(-.23, len(x) - .77))
    save(fig, output, 'tilt_score')

    slope, intercept = np.polyfit(x, estimates, 1)
    fitted = intercept + slope * x
    r_squared = 1 - np.sum((estimates - fitted) ** 2) / np.sum((estimates - estimates.mean()) ** 2)
    x_dense = np.linspace(x[0], x[-1], 200)
    bootstrap_slopes, bootstrap_intercepts = np.polyfit(x, boot.T, 1)
    bootstrap_fits = bootstrap_intercepts[:, None] + bootstrap_slopes[:, None] * x_dense
    fit_low, fit_high = np.quantile(bootstrap_fits, [.025, .975], axis=0)
    fig, ax = plt.subplots(figsize=(6.8, 3.15), layout='constrained')
    style_axis(ax)
    fill_gradient(ax, x_dense, fit_low, fit_high)
    ax.plot(x, fitted, color=BLUE, linewidth=1.65)
    ax.set_xticks(x, ticks, fontsize=7)
    ax.set(xlabel='GPT Model', ylabel='TILT Score', xlim=(-.23, len(x) - .77))
    save(fig, output, 'tilt_score_linear')

    fig, ax = plt.subplots(figsize=(6.8, 3.45), layout='constrained')
    normalized = normalize_dimensions(means, upper)
    cmap = LinearSegmentedColormap.from_list('dimensions', ['#f7f8f6', '#a6ccda', BLUE])
    image = ax.pcolormesh(np.arange(len(dimensions) + 1) - .5,
                          np.arange(len(MODELS) + 1) - .5, normalized,
                          cmap=cmap, vmin=0, vmax=100 * 2 / 3, rasterized=False)
    ax.invert_yaxis()
    headers = ('Communication', 'We / shared\nidentity', 'Affiliation', 'Authenticity\nindex',
               'Politeness', 'Certitude')
    ax.set_xticks(range(len(dimensions)), headers, fontsize=7.5)
    ax.set_yticks(x, labels, fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(.5, len(dimensions) - .5), minor=True)
    ax.set_yticks(np.arange(.5, len(MODELS) - .5), minor=True)
    ax.grid(which='minor', color='white', linewidth=.9)
    for (i, j), value in np.ndenumerate(means):
        ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=8,
                color='white' if normalized[i, j] > 49 else INK)
    bar = fig.colorbar(image, ax=ax, fraction=.025, pad=.025)
    bar.solids.set_rasterized(False)
    bar.set_label('Normalized dimension mean', fontsize=8)
    bar.ax.tick_params(labelsize=8, length=2)
    save(fig, output, 'tilt_dimensions_heatmap')

    analysis.write_csv(output / 'tilt_scores.csv', [
        dict(model=model, label=labels[i], n_questions=len(ids), tilt_score=estimates[i],
             ci95_low=low[i], ci95_high=high[i], **dict(zip(dimensions, means[i])),
             tilt_score_sensitivity=sensitivity[:, i].mean(),
             sensitivity_ci95_low=sensitivity_low[i], sensitivity_ci95_high=sensitivity_high[i])
        for i, model in enumerate(MODELS)
    ])
    (output / 'tilt_reference.json').write_text(json.dumps(reference, indent=2) + '\n')
    (output / 'report.md').write_text(f"""# TILT across nine GPT models

## TILT score

![TILT scores across nine GPT models with a graded confidence band](tilt_score.png)

Points show mean TILT scores on {len(ids)} matched PRISM prompts. The shaded band's outer edges
show pointwise 95% paired-question bootstrap intervals based on {bootstrap_resamples:,} resamples,
with the nine-model reference held fixed. Models are equally spaced in display order.
Dates under the model names indicate the first public API release of each model family.

[Vector PDF](tilt_score.pdf) · [Scores and intervals](tilt_scores.csv)

### Linear trend

![Straight-line TILT fit with a gradient confidence band](tilt_score_linear.png)

An ordinary least-squares fit to the nine model means gives {slope:.2f} TILT points
per model position ($R^2 = {r_squared:.2f}$). The fit is descriptive and uses model
position as its predictor. The gradient band's edges show pointwise 95% bootstrap
intervals for the fitted line. A new line was fitted to the model means in each
paired-question resample, with the nine-model reference held fixed.

[Vector PDF](tilt_score_linear.pdf)

## TILT dimensions

![Six LIWC22 dimensions across the nine GPT models](tilt_dimensions_heatmap.png)

Cells show matched-prompt means. The authenticity index is measured in index points.
All other cells show percentages of words. Color represents the fixed-reference normalized score; cell labels show the original LIWC units.

[Vector PDF](tilt_dimensions_heatmap.pdf)

## Reference cohort

Each dimension is scaled by 100 divided by 1.5 times the largest of the nine GPT model
means. TILT is the weighted average of the six normalized dimensions. Scores can
exceed 100. The sensitivity analysis uses the mean plus three population standard
deviations of the same nine model means as its upper benchmark. [Scores and intervals](tilt_scores.csv)
include both calibrations.

[Reference parameters and prompt IDs](tilt_reference.json) · [Previous report](../run1_gpt6_extension/report.md)

Regenerate from the Research directory with `python3 -m analysis.gpt_models.plot_paper`.
""")
    print(output / 'report.md')


if __name__ == '__main__':
    main()
