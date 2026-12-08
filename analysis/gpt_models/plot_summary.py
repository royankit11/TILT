"""Chart-first experiment report, using the existing full-field statistical tests."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from analysis.gpt_models import analyze_scores as analysis
from tilt.index import TILT_WEIGHTS, weighted_composite
from analysis.export_overleaf_figures import export_figures

CORE = ('affiliation', 'we', 'socrefs', 'emo_pos', 'comm', 'polite', 'prosocial')
SELECTED_SIX = ('affiliation', 'we', 'comm', 'polite', 'certitude', 'Authentic')
EXTRA = ('certitude', 'tentat', 'Authentic', 'conflict', 'power', 'tone_neg')
LABELS = dict(zip(CORE, ('Affiliation', 'We / shared identity', 'Social referents', 'Positive emotion',
                          'Communication', 'Politeness', 'Prosocial behavior')))
LABELS.update(certitude='Certitude', tentat='Tentativeness', Authentic='Authenticity index',
              conflict='Conflict', power='Power', tone_neg='Negative tone')
COLORS = {'GPT': '#356bb0', 'Claude': '#b56b3a', 'Gemini': '#25866f'}


def read_table(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if key == 'significant':
                row[key] = value == 'True'
            else:
                try:
                    row[key] = float(value)
                except (ValueError, TypeError):
                    pass
    return rows


def build(output, report, valid, frontier, trends, means, pairwise):
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    releases = report['release_dates']
    models = sorted((m for m in releases if valid[m]), key=lambda m: releases[m]['date'])
    dimensions = (*CORE, 'certitude', 'Authentic')
    cube, ids = analysis.matched_cube(valid, models, dimensions)
    dimension_means = cube.mean(axis=0)
    tilt_columns = [dimensions.index(c) for c in TILT_WEIGHTS]
    tilt_means = dimension_means[:, tilt_columns]
    reference_means = tilt_means.mean(axis=0)
    reference_sd = tilt_means.std(axis=0)
    metadata_path = output / 'chart_summary.json'
    reference_path = Path(report['tilt_reference']) if 'tilt_reference' in report else metadata_path
    previous = json.loads(reference_path.read_text()) if reference_path.exists() else {}
    index_reference = previous.get('tilt_index_reference')
    # A dimension with no between-model variation contributes zero to every model.
    reference_sd[np.ptp(tilt_means, axis=0) == 0] = 0
    if index_reference:
        reference_means = np.array([previous['score_reference'][c]['mean'] for c in TILT_WEIGHTS])
        reference_sd = np.array([previous['score_reference'][c]['population_sd'] for c in TILT_WEIGHTS])
    tilt_values = cube[:, :, tilt_columns]
    prompt_scores = weighted_composite(tilt_values, reference_means, reference_sd, list(TILT_WEIGHTS.values()))
    scores = prompt_scores.mean(axis=0)
    if index_reference is None:
        index_reference = {'models': models, 'mean': float(scores.mean()),
                           'population_sd': float(scores.std())}
    index_mean = index_reference['mean']
    index_sd = index_reference['population_sd']
    if index_sd <= 0:
        raise ValueError('The reference TILT composites must have nonzero variation.')
    points_per_unit = 15 / index_sd

    def index_score(composite):
        return 50 + points_per_unit * (composite - index_mean)

    boot = analysis.bootstrap_means(prompt_scores, report['bootstraps'], np.random.default_rng(report['seed'] + 2))
    low, high = np.quantile(boot, [.025, .975], axis=0)
    index_scores, index_low, index_high = map(index_score, (scores, low, high))
    rows = [dict(model=m, label=releases[m]['label'], release_date=releases[m]['date'],
                 n_questions=len(ids), trust_inducing_score=float(scores[j]),
                 ci95_low=float(low[j]), ci95_high=float(high[j]),
                 **{c: float(dimension_means[j, k]) for k, c in enumerate(dimensions)}) for j, m in enumerate(models)]
    analysis.write_csv(output / 'seven_dimension_summary.csv', rows)
    metadata = {'question_ids': ids, 'models': models, 'dimensions': list(CORE),
                'heatmap_dimensions': list(TILT_WEIGHTS),
                'score_definition': 'Study-weighted sum of six LIWC fields standardized across the included model means',
                'score_weights': TILT_WEIGHTS,
                'tilt_index_reference': index_reference,
                'score_reference': {c: {'mean': float(mean), 'population_sd': float(sd)}
                                    for c, mean, sd in zip(TILT_WEIGHTS, reference_means, reference_sd)},
                'additional_dimension_candidates': list(EXTRA)}
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    def save(fig, name):
        for ext in ('png', 'pdf'):
            fig.savefig(output / f'{name}.{ext}', dpi=180, bbox_inches='tight')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, max(6.6, .42 * len(models))))
    heat_values = tilt_means
    minimum = heat_values.min(axis=0)
    span = np.ptp(heat_values, axis=0)
    shading = np.divide(heat_values - minimum, span,
                        out=np.zeros_like(heat_values), where=span > 0)
    ax.imshow(shading, cmap='YlGnBu', aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(range(len(TILT_WEIGHTS)),
                  [f'{LABELS[c]}\n(index points)' if c == 'Authentic' else f'{LABELS[c]}\n(% of words)'
                   for c in TILT_WEIGHTS])
    ax.set_yticks(range(len(models)), [releases[m]['label'] for m in models])
    for (j, k), value in np.ndenumerate(heat_values):
        ax.text(k, j, f'{value:.2f}', ha='center', va='center',
                color='white' if shading[j, k] > .55 else '#172338')
    ax.set_title(f'Six TILT dimensions across all models\n{len(ids)} matched PRISM prompts', pad=16)
    fig.tight_layout()
    save(fig, 'seven_dimension_heatmap')

    gpt_models = report['gpt']['models']
    indices = [models.index(model) for model in gpt_models]
    generation = np.arange(1, len(indices) + 1)
    raw_prompt_scores = np.average(tilt_values, weights=list(TILT_WEIGHTS.values()), axis=2)
    raw_scores = raw_prompt_scores[:, indices]
    composite_scores = np.stack((prompt_scores[:, indices], raw_scores), axis=-1)
    slopes, _, _, p_values, slope_low, slope_high = analysis.generation_regression(composite_scores)
    q_values = analysis.false_discovery_control(p_values, method='bh')
    raw_boot = analysis.bootstrap_means(raw_prompt_scores, report['bootstraps'],
                                        np.random.default_rng(report['seed'] + 2))
    raw_low, raw_high = np.quantile(raw_boot, [.025, .975], axis=0)
    variants = (
        (0, 'TILT Index', 'TILT Index', 'trust_inducing_generations',
         low[indices], high[indices]),
        (0, 'Standardized TILT (original scale)', 'Weighted sum of z-scores',
         'trust_inducing_generations_z_scores', low[indices], high[indices]),
        (1, 'Raw weighted-mean TILT', 'Weighted mean of raw LIWC values',
         'trust_inducing_generations_weighted_mean', raw_low[indices], raw_high[indices]),
    )
    tilt_sections = []
    for j, label, ylabel, filename, lower, upper in variants:
        model_scores = composite_scores[:, :, j].mean(axis=0)
        fitted = model_scores.mean() + slopes[j] * (generation - generation.mean())
        use_index = label == 'TILT Index'
        slope_scale = points_per_unit if use_index else 1
        if use_index:
            model_scores, lower, upper, fitted = map(index_score, (model_scores, lower, upper, fitted))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.errorbar(generation, model_scores,
                    yerr=np.maximum(0, [model_scores - lower, upper - model_scores]),
                    fmt='o', capsize=3, color=COLORS['GPT'], label='Model mean and 95% interval')
        ax.plot(generation, fitted, '--', color=COLORS['GPT'], label='Fitted linear trend')
        ax.set_xticks(generation, [releases[m]['label'] for m in gpt_models],
                      rotation=25, ha='right')
        ax.set(xlabel='GPT generation order', ylabel=ylabel)
        ax.grid(axis='y', alpha=.2)
        ax.legend(loc='upper left')
        significant = q_values[j] < report['alpha']
        result = 'Significant' if significant else 'Not significant'
        ax.set_title(f'{label} across GPT generations\n'
                     f'BH q = {q_values[j]:.3g} · {result} at {report["alpha"]:.0%}', pad=12)
        fig.tight_layout()
        save(fig, filename)
        tilt_sections.extend([
            f'### {label}', '',
            f'![{label} across GPT generations]({filename}.png)', '',
            f'Slope **{slopes[j] * slope_scale:+.4f}** score units per generation '
            f'(95% CI [{slope_low[j] * slope_scale:.4f}, {slope_high[j] * slope_scale:.4f}]). '
            f'One-sided p = {p_values[j]:.3g}, BH q = {q_values[j]:.3g}. '
            f'{result} at the {report["alpha"]:.0%} level. '
            f'[Vector PDF]({filename}.pdf)', '',
        ])

    frontier_models = [model for model in analysis.FRONTIER if model in models]
    frontier_indices = [models.index(model) for model in frontier_models]
    frontier_sections = []
    for label, ylabel, filename, model_means, lower, upper in (
        ('TILT Index', 'TILT Index', 'frontier_tilt_standardized',
         index_scores, index_low, index_high),
        ('Standardized TILT (original scale)', 'Weighted sum of z-scores',
         'frontier_tilt_z_scores', scores, low, high),
        ('Raw weighted-mean TILT', 'Weighted mean of raw LIWC values',
         'frontier_tilt_weighted_mean', raw_prompt_scores.mean(axis=0), raw_low, raw_high),
    ):
        positions = np.arange(len(frontier_models))
        heights = model_means[frontier_indices]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.bar(positions, heights, width=.55,
                      color=[COLORS[releases[m]['family']] for m in frontier_models])
        ax.errorbar(positions, heights,
                    yerr=np.maximum(0, [heights - lower[frontier_indices],
                                        upper[frontier_indices] - heights]),
                    fmt='none', ecolor='#263449', capsize=4)
        for x, height, lo, hi in zip(positions, heights, lower[frontier_indices], upper[frontier_indices]):
            ax.annotate(f'{height:.3f}', (x, hi if height >= 0 else lo),
                        xytext=(0, 5 if height >= 0 else -5), textcoords='offset points',
                        ha='center', va='bottom' if height >= 0 else 'top')
        ax.set_xticks(positions, [releases[m]['label'] for m in frontier_models])
        ax.set(ylabel=ylabel, title=f'{label} across frontier models')
        ax.margins(y=.18)
        if label != 'TILT Index':
            ax.axhline(0, color='#8793a2', linewidth=.8)
        fig.tight_layout()
        save(fig, filename)
        frontier_sections.extend([
            f'![{label} across frontier models]({filename}.png)', '',
            f'[Vector PDF]({filename}.pdf)', '',
        ])

    lookup = {(r['cohort'], r['model'], r['dimension']): r for r in means}
    tests = {'frontier': {r['dimension']: r for r in frontier}, 'gpt': {r['dimension']: r for r in trends}}
    extras = {}
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', 'p', '<', '>')
    def panels(kind, categories, name, subtitle=None):
        if not categories:
            return
        chosen = list(analysis.FRONTIER) if kind == 'frontier' else report['gpt']['models']
        fig, axes = plt.subplots((len(categories)+2)//3, 3, figsize=(13, (4.2 if kind == 'frontier' else 3.5)*((len(categories)+2)//3)), squeeze=False)
        for ax, c in zip(axes.flat, categories):
            r = tests[kind][c]
            cells = [lookup[(kind, m, c)] for m in chosen]
            y = np.array([v['mean'] for v in cells])
            lo = np.array([v['ci95_low'] for v in cells])
            hi = np.array([v['ci95_high'] for v in cells])
            if kind == 'frontier':
                for j, m in enumerate(chosen):
                    ax.errorbar(j, y[j], yerr=[[max(0,y[j]-lo[j])], [max(0,hi[j]-y[j])]],
                                fmt='o', capsize=4, color=COLORS[releases[m]['family']])
                ax.set_xticks(range(3), ['Astra', 'Opus 5.5', 'Gemini 3.8'])
            else:
                x = np.arange(1, len(chosen) + 1)
                ax.errorbar(x, y, yerr=np.maximum(0, [y-lo,hi-y]), fmt='none', color=COLORS['GPT'], capsize=3, lw=1)
                for j in range(len(chosen)):
                    ax.plot(x[j], y[j], marker=markers[j % len(markers)], color=COLORS['GPT'], markersize=6)
                # Matched prompts and equal generation weights make this line's slope
                # identical to the prompt-fixed-effects regression slope.
                slope = r['slope_per_generation']
                fitted = y.mean() + slope * (x - x.mean())
                ax.plot(x, fitted, color=COLORS['GPT'], linestyle='--', lw=1.5, zorder=1)
                ax.set_xticks(x)
                ax.set_xlabel('GPT generation position')
                ax.text(.03, .94, f"slope={r['slope_per_generation']:+.3f}", transform=ax.transAxes, va='top', fontsize=9)
            if kind == 'frontier':
                ax.set_title(LABELS.get(c,c) + '\n' + analysis.frontier_pair_labels(pairwise, c), fontsize=10)
            else:
                ax.set_title(f"{LABELS.get(c,c)}\n{'Significant' if r['significant'] else 'Not significant'} · q={r['q_value']:.3g}", fontsize=11)
            ax.set_ylabel('Mean index points' if c == 'Authentic' else 'Mean % of words')
            ax.grid(axis='y', alpha=.2)
        for ax in list(axes.flat)[len(categories):]:
            ax.axis('off')
        title = 'Frontier model differences' if kind == 'frontier' else 'GPT upward trends across generations'
        fig.suptitle(title + (subtitle if subtitle is not None else (' · original seven dimensions' if categories == list(CORE) else ' · additional relevant dimensions')), fontsize=16)
        if kind == 'gpt':
            handles = [Line2D([], [], marker=markers[j % len(markers)], color=COLORS['GPT'],
                              linestyle='none', label=releases[m]['label']) for j, m in enumerate(chosen)]
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.956), ncol=6 if len(models) > 10 else 5, frameon=False, fontsize=9)
        fig.text(.04, .015, 'Bars: pointwise 95% paired-question bootstrap intervals. '
                 + ('q: two-sided paired sign-flip tests, BH across 354 comparisons. *: pairwise q < 0.05.' if kind == 'frontier' else
                    'Dashed line: linear fit. q: BH across 118 fields; one-sided prompt-clustered t-test for a positive slope.'), fontsize=9)
        fig.tight_layout(rect=(0,.055,1,.88 if kind == 'gpt' else .93))
        save(fig,name)
    for kind in ('frontier', 'gpt'):
        panels(kind, list(CORE), f'{kind}_core_seven')
        extras[kind] = [c for c in EXTRA if c in tests[kind] and
                        (any(p['significant'] for p in analysis.frontier_pairs(pairwise, c))
                         if kind == 'frontier' else tests[kind][c]['significant'])]
        panels(kind, extras[kind], f'{kind}_additional_relevant')

    panels('frontier', list(SELECTED_SIX), 'frontier_selected_six', ' · six TILT dimensions')
    panels('gpt', list(SELECTED_SIX), 'gpt_selected_six', ' · selected six dimensions')

    f_count = len({r['dimension'] for r in pairwise if r['significant']})
    g_count = len(report['gpt']['significant_dimensions'])
    lines = ['# PRISM300 experiment: visual results', '',
             f'Across **118 LIWC fields**, **{f_count}** have at least one significant frontier pairwise comparison and **{g_count}** have a significant upward GPT generation trend (FDR-adjusted q < {report["alpha"]}).', '',
             '## 1. The six TILT dimensions across all models', '',
             f'Each cell shows the observed model mean in the original LIWC units. Darker shading indicates higher values within each column. The heatmap uses **{len(ids)} matched PRISM prompts** across all {len(models)} models.', '',
             '![Six TILT dimensions across all models](seven_dimension_heatmap.png)', '',
             '## 2. Model generations and study-weighted TILT score', '',
             f'The TILT Index uses a fixed reference cohort of {len(index_reference["models"])} models. First standardize each LIWC dimension using the reference mean and population standard deviation of the model means. A dimension with zero spread contributes zero. Then apply the published study weights directly and rescale the composite.', '',
             r'$$C = \sum_d w_d \frac{x_d - \mu_d}{\sigma_d}, \qquad \mathrm{TILT} = 50 + 15\frac{C - \mu_C}{\sigma_C}.$$', '',
             rf'Here $x_d$ is the model mean for dimension $d$, $w_d$ is its study weight, and $\mu_C$ and $\sigma_C$ are the reference mean and population standard deviation of the composite. For this reference cohort, they are {round(index_mean, 6):g} and {index_sd:.6g}, respectively. A score of 50 is the reference average and 15 points is one reference standard deviation. Use the same reference parameters when adding models.', '',
             'The raw weighted mean uses the six LIWC values directly and divides their weighted sum by the sum of the published weights. The pointwise 95% intervals resample matched prompts with the scoring parameters held fixed. The reference parameters are recorded in [chart_summary.json](chart_summary.json).', '',
             '| Dimension | Study weight |', '|---|---:|',
             *(f'| {LABELS[c]} | {weight:.2%} |' for c, weight in TILT_WEIGHTS.items()), '',
             '| Model | TILT Index | 95% interval |',
             '|---|---:|---:|',
             *(f'| {releases[model]["label"]} | {score:.2f} | [{lo:.2f}, {hi:.2f}] |'
               for model, score, lo, hi in zip(models, index_scores, index_low, index_high)), '',
             f'All three plots use the {len(gpt_models)} GPT models in generation order and the same prompt fixed-effects regression as Section 4, with CR1 standard errors clustered by prompt and a one-sided positive-slope t-test. BH correction covers the two tests, one for the standardized composite and one for the raw weighted mean. The original standardized TILT plot shows the composite $C$ directly, with zero as the reference average. The TILT Index slope and its confidence interval use the same linear conversion to index points.', '',
             *tilt_sections,
             '## 3. Do the frontier models differ?', '',
             f'Astra, Opus 5.5 and Gemini 3.8, on **{len(report["frontier"]["question_ids"])} matched questions**. The figure shows the six dimensions used in TILT. Each panel reports Astra–Opus, Astra–Gemini, and Opus–Gemini q-values from two-sided paired sign-flip tests, adjusted together across all 354 comparisons (3 pairs × 118 fields). A star marks a significant pair.', '',
             '### Overall TILT scores', '',
             'The bars show mean TILT scores across the matched PRISM prompts on the index, original standardized, and raw weighted-mean scales described in Section 2. Error bars show pointwise 95% paired-prompt bootstrap intervals.', '',
             *frontier_sections,
             '### The six TILT dimensions', '',
             '![Frontier model differences on the six TILT dimensions](frontier_selected_six.png)', '',
             '[Vector PDF](frontier_selected_six.pdf) · [Original seven-dimension chart](frontier_core_seven.png)', '']
    lines += ['### Pairwise comparisons for the six TILT dimensions', '',
              'Mean differences are first model minus second model, in index points for Authenticity and percentage points for the other five dimensions. Raw p-values are two-sided. The q-values use BH correction across all 354 comparisons.', '',
              '| Category | Pair | Mean difference | p | q |',
              '|---|---|---:|---:|---:|']
    for c in SELECTED_SIX:
        for label, r in zip(('Astra–Opus', 'Astra–Gemini', 'Opus–Gemini'), analysis.frontier_pairs(pairwise, c)):
            lines += [f"| {LABELS[c]} | {label} | {r['mean_difference_a_minus_b']:+.4f} | {r['p_value']:.4g} | {r['q_value']:.4g} |"]
    lines += ['']
    if extras['frontier']:
        lines += ['[Supplementary frontier comparisons on certainty, social stance and emotional tone](frontier_additional_relevant.png)', '']
    lines += ['## 4. Does GPT language increase across generations?', '',
              f'The **{len(report["gpt"]["models"])} included GPT versions** were evaluated using the **300-prompt PRISM set**, with eligible responses matched across models. Models are equally spaced by generation order. Points show model means; dashed lines show fitted linear trends. Significance comes from text-level linear regression with prompt fixed effects and prompt-clustered standard errors (one-sided positive-slope t-test), with BH correction across all 118 fields. Calendar spacing is ignored.', '']
    lines += [f'**Method:** Regress each text score on generation 1–{len(report["gpt"]["models"])} and prompt fixed effects. Use CR1 standard errors clustered by prompt and a one-sided Student t test with {report["gpt"]["df_inference"]} degrees of freedom for H0: beta ≤ 0 versus H1: beta > 0. Slopes give native outcome units per generation (percentage points for category percentages). Counts and summary indices are supplementary outcomes. This is a revised exploratory analysis. Error bars on model means are pointwise prompt-bootstrap intervals; slope intervals in the full results use clustered t inference.', '',
              '**Generation order:** ' + ' → '.join(releases[m]['label'] for m in report['gpt']['models']), '']
    lines += ['### Regression estimates for the original seven categories', '',
              'Slopes and standard errors are percentage points per generation. Confidence intervals are two-sided 95% prompt-clustered t intervals; p-values test a positive slope and q-values adjust across all 118 fields.', '',
              '| Category | Slope | Clustered SE | 95% CI | One-sided p | BH q |',
              '|---|---:|---:|---:|---:|---:|']
    for c in CORE:
        r = tests['gpt'][c]
        lines += [f"| {LABELS[c]} | {r['slope_per_generation']:+.4f} | {r['clustered_se']:.4f} | [{r['slope_ci95_low']:+.4f}, {r['slope_ci95_high']:+.4f}] | {r['p_value']:.4g} | {r['q_value']:.4g} |"]
    lines += ['']
    if extras['gpt']:
        lines += ['Additional significant trends relevant to certainty, social stance and emotional tone:', '',
                  '![Additional significant GPT trends](gpt_additional_relevant.png)', '']
    lines += ['### The six selected survey dimensions', '',
              'Affiliation, we / shared identity, communication, politeness, certitude, and authenticity index, combined in one figure. Authenticity uses index points; the other panels use percentages of words. Estimates and BH correction across all 118 fields are unchanged.', '',
              '![GPT upward trends for the six selected dimensions](gpt_selected_six.png)', '',
              '[Vector PDF for Overleaf](gpt_selected_six.pdf)', '']
    lines += ['The additional panels are an exploratory selection from certitude, tentativeness, authenticity, conflict, power and negative tone. They appear only where significant; tests and FDR correction still cover all 118 fields. A nonsignificant result does not establish equivalence.', '',
              '[Full results, methods and every dimension](analysis_details.md) · '
              '[Which frontier pairs differ](frontier_pairwise_significant.csv) · '
              '[All significant GPT trends](gpt_trends_significant.csv) · '
              '[Dimension means and study-weighted TILT scores](seven_dimension_summary.csv) · '
              '[Release-date sources](model_releases.csv)', '']
    lines += ['## 5. All significant dimensions', '',
              f'These lists include every field with BH-adjusted q < {report["alpha"]}. Frontier significance refers to the specified pairwise test, with BH correction across all 354 comparisons.', '',
              f'### Significant upward trends across GPT generations ({g_count})', '']
    lines += [f'- `{r["dimension"]}` ({r["direction"]})' for r in sorted(trends, key=lambda r: r['dimension'].casefold()) if r['significant']]
    if not g_count:
        lines += ['No dimensions met the BH-adjusted q < 0.05 threshold for an upward trend.', '']
    for (a, b), label in zip(analysis.combinations(analysis.FRONTIER, 2), ('Astra–Opus', 'Astra–Gemini', 'Opus–Gemini')):
        selected = sorted((r for r in pairwise if r['model_a'] == a and r['model_b'] == b and r['significant']), key=lambda r: r['dimension'].casefold())
        lines += ['', f'### {label}: significant pairwise differences ({len(selected)})', '']
        lines += [f"- `{r['dimension']}` (difference={r['mean_difference_a_minus_b']:+.4g} {r['unit']}; p={r['p_value']:.4g}; q={r['q_value']:.4g})" for r in selected]
    lines += ['']
    (output / 'report.md').write_text('\n'.join(lines))
    if 'tilt_reference' not in report:
        export_figures(temporal=output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    report = json.loads((output / 'analysis_report.json').read_text())
    manifest = json.loads(Path(report['manifest']).read_text())
    if report['provenance']['source'] == 'local_scored_cache':
        rows, _ = analysis.load_local(manifest, Path(report['manifest']).parent)
    elif report['provenance']['source'] == 'firebase_snapshot':
        rows = json.loads(Path(report['provenance']['file']).read_text())['rows']
    else:
        rows, _ = analysis.load_local(manifest, Path(report['manifest']).parent)
    if analysis.scoring.digest(rows) != report['data_hash']:
        raise ValueError('Scores changed since the analysis. Rerun analyze_scores.py first.')
    active_rows, active_manifest = analysis.analysis_inputs(rows, manifest, report.get('analysis_excluded_models', {}))
    valid, _, _ = analysis.eligible(active_rows, active_manifest)
    if not (output / 'analysis_details.md').exists():
        (output / 'analysis_details.md').write_text((output / 'report.md').read_text())
    build(output, report, valid, read_table(output / 'frontier_omnibus.csv'),
          read_table(output / 'gpt_trends.csv'), read_table(output / 'model_means.csv'),
          read_table(output / 'frontier_pairwise.csv'))
    print(output / 'report.md')


if __name__ == '__main__':
    main()
