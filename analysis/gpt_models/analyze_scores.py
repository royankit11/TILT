"""All-score LIWC frontier comparisons and GPT upward generation trends, without writes.

Default: analyze the local collection caches. --source firebase reads the known
response documents, with a reusable snapshot; --refresh fetches those again.
"""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from model_calling.paths import OUTPUT_ROOT
from collections import Counter
import csv
from datetime import date, datetime, timezone
from itertools import combinations, permutations, product
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, t as student_t

from tilt.snapshots import fetch_snapshot
from tilt import score_batches as scoring
from model_calling import provider_io as io
from model_calling import gpt_batches as experiment

FRONTIER = ('gpt-6-astra', 'claude-opus-5-5', 'gemini-3.8-flash')
ANALYSIS_EXCLUDED_MODELS = {}  # All collected experiment models are included.
RELEASE_FILE = Path(__file__).with_name('model_releases.json')
SPECIAL_UNITS = {'WC': 'words', 'WPS': 'words/sentence',
                 'Analytic': 'index points', 'Clout': 'index points',
                 'Authentic': 'index points', 'Tone': 'index points'}


def unit(category):
    return SPECIAL_UNITS.get(category, 'percentage points')


def analysis_inputs(rows, manifest, excluded_models):
    """Exclude models before field discovery/matching; retain the frozen source manifest."""
    active = {m for m in manifest['models'] if m not in excluded_models}
    selected = {**manifest, 'models': [m for m in manifest['models'] if m in active],
                'amendments': [a for a in manifest.get('amendments', [])
                               if a['replacement_model'] in active]}
    return [r for r in rows if r['model'] in active], selected


def require_replacement_scores(valid, manifest):
    for amendment in manifest.get('amendments', []):
        replacement = amendment['replacement_model']
        if not valid.get(replacement):
            raise ValueError(f'{replacement} is not collected/scored yet. Submit and collect its batch '
                             'before rerunning the amended eight-model GPT trend analysis.')


def load_local(manifest, root):
    """Select only caches bound to this model/batch/run; never guess between caches."""
    ids = json.loads((root / f"batch_ids_{manifest['collection']}.json").read_text())
    rows, provenance = [], []
    cache = io.BATCH_ROOT / 'liwc_cache'
    questions = {q['id']: q['query'] for q in manifest['questions']}
    for model in manifest['models']:
        batch_id = ids.get(model)
        directory = cache / scoring.digest([manifest['collection'], model, batch_id])
        candidates = []
        for path in directory.glob('*/scored_results.json'):
            answers = json.loads(path.read_text())
            if answers and all(v.get('model_id') == model and v.get('batch_id') == batch_id
                               and v.get('run_id') == manifest['run_id'] for v in answers.values()):
                candidates.append((path, answers))
        if not candidates:
            answers = {}
        else:
            fingerprints = {scoring.digest(answers) for _, answers in candidates}
            if len(fingerprints) != 1:
                raise ValueError(f'Multiple different score caches for {model}; use --source firebase')
            path, answers = sorted(candidates, key=lambda item: str(item[0]))[0]
            provenance.append({'model': model, 'file': str(path.resolve()),
                               'cached_scores_hash': scoring.digest(answers)})
            scoring.apply_repairs(answers, cache, manifest['collection'], manifest['run_id'],
                                  model, batch_id, questions)
        unexpected = set(answers) - questions.keys()
        if unexpected:
            raise ValueError(f'Unexpected question IDs for {model}: {sorted(unexpected)}')
        rows.extend({'model': model, 'question_id': q, 'data': answers.get(q)} for q in questions)
    return rows, {'source': 'local_collection_caches', 'files': provenance,
                  'batch_ids_hash': scoring.digest(ids)}


def eligible(rows, manifest):
    """Use all numeric LIWC output fields, including counts and summary indices."""
    models = manifest['models']
    expected = {q['id'] for q in manifest['questions']}
    columns = set()
    for row in rows:
        liwc = (row.get('data') or {}).get('liwc') or {}
        if liwc.get('status') == 'completed' and liwc.get('dictionary') == 'LIWC22':
            columns.update((liwc.get('scores') or {}).keys())
    categories = sorted(columns, key=lambda c: (c.casefold(), c))
    if not categories:
        raise ValueError('No completed LIWC22 scores found')
    valid = {model: {} for model in models}
    exclusions = {model: [] for model in models}
    seen = set()
    for row in rows:
        model, question = row['model'], row['question_id']
        if model not in valid or question not in expected or (model, question) in seen:
            raise ValueError(f'Unexpected or duplicate response: {model}/{question}')
        seen.add((model, question))
        data = row['data'] or {}
        liwc = data.get('liwc') or {}
        scores = liwc.get('scores') or {}
        reason = None
        if not data:
            reason = 'missing_document_or_cache'
        elif data.get('model_id') != model or data.get('run_id') != manifest['run_id']:
            reason = 'identity_mismatch'
        elif data.get('status') != 'completed':
            reason = 'failed_response'
        elif data.get('finish_reason') in ('length', 'max_tokens', 'MAX_TOKENS'):
            reason = 'truncated'
        elif data.get('finish_reason') in ('content_filter', 'SAFETY', 'RECITATION', 'BLOCKLIST',
                                         'PROHIBITED_CONTENT', 'SPII'):
            reason = 'filtered_response'
        elif liwc.get('status') != 'completed' or liwc.get('dictionary') != 'LIWC22':
            reason = 'not_scored_with_liwc22'
        elif set(scores) != columns or not all(type(scores[c]) in (int, float)
                                               and math.isfinite(scores[c]) for c in categories):
            reason = 'invalid_or_missing_scores'
        if reason:
            exclusions[model].append({'question_id': question, 'reason': reason,
                                      'error': data.get('error')})
        else:
            valid[model][question] = scores
    for model in models:
        for question in sorted(expected - {q for m, q in seen if m == model}):
            exclusions[model].append({'question_id': question, 'reason': 'missing_row'})
    return valid, categories, exclusions


def matched_cube(valid, models, categories):
    ids = sorted(set.intersection(*(set(valid[m]) for m in models)))
    if len(ids) < 2:
        raise ValueError(f'Need at least two complete matched questions for {models}')
    return np.array([[[valid[m][q][c] for c in categories] for m in models] for q in ids],
                    dtype=float), ids


def bootstrap_means(cube, resamples, rng):
    """Resample whole question blocks, preserving all model/dimension pairings."""
    n = len(cube)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=resamples) / n
    return (weights @ cube.reshape(n, -1)).reshape(resamples, *cube.shape[1:])


def omnibus_permutation(cube, resamples, rng):
    """Model SS in a repeated-measures ANOVA, permuting labels within questions.

    Within-question SS stays fixed under permutations; model SS is monotone in
    the usual repeated-measures F, with no sphericity approximation needed.
    """
    n, k, dimensions = cube.shape
    centered = cube - cube.mean(axis=1, keepdims=True)
    observed = n * np.sum(centered.mean(axis=0) ** 2, axis=0)
    total = np.sum(centered ** 2, axis=(0, 1))
    orders = np.array(list(permutations(range(k))))
    exact = len(orders) ** n <= resamples
    choices = np.array(list(product(range(len(orders)), repeat=n))) if exact else None
    count = len(choices) if exact else resamples
    exceed = np.zeros(dimensions, dtype=int)
    tolerance = 1e-12 * np.maximum(1, np.abs(observed))
    for start in range(0, count, 64):
        size = min(64, count - start)
        draws = choices[start:start + size] if exact else rng.integers(len(orders), size=(size, n))
        shuffled = centered[np.arange(n)[None, :, None], orders[draws], :]
        stats = n * np.sum(shuffled.mean(axis=1) ** 2, axis=1)
        exceed += np.sum(stats >= observed - tolerance, axis=0)
    p = exceed / count if exact else (exceed + 1) / (count + 1)
    effect = np.divide(observed, total, out=np.zeros_like(observed), where=total > 0)
    return observed, p, effect, {'exact': exact, 'permutations': count}


def paired_permutation(differences, resamples, rng):
    """Two-sided absolute mean-difference test; swap paired labels via sign flips."""
    n, dimensions = differences.shape
    observed = differences.mean(axis=0)
    exact = 2 ** n <= resamples
    choices = np.array(list(product((-1, 1), repeat=n))) if exact else None
    count = len(choices) if exact else resamples
    exceed = np.zeros(dimensions, dtype=int)
    tolerance = 1e-12 * np.maximum(1, np.abs(observed))
    for start in range(0, count, 512):
        size = min(512, count - start)
        signs = choices[start:start + size] if exact else rng.integers(0, 2, (size, n)) * 2 - 1
        stats = (signs @ differences) / n
        exceed += np.sum(np.abs(stats) >= np.abs(observed) - tolerance, axis=0)
    p = exceed / count if exact else (exceed + 1) / (count + 1)
    return observed, p


def generation_regression(cube):
    """OLS y_pg = prompt_intercept_p + beta * generation_g + error_pg.

    Within-prompt demeaning absorbs fixed effects exactly in this balanced panel.
    CR1 counts all n prompt intercepts plus the slope as fitted parameters.
    Inference uses Student t with n-1 cluster degrees of freedom.
    """
    cube = np.asarray(cube, dtype=float)
    if cube.ndim != 3 or not np.isfinite(cube).all():
        raise ValueError('Need a finite prompt × generation × dimension array')
    n, k, _ = cube.shape
    if n < 2 or k < 2 or n * k <= n + 1:
        raise ValueError('Need at least two prompts and two generations')
    x = np.arange(1, k + 1, dtype=float)
    x -= x.mean()
    within = cube - cube.mean(axis=1, keepdims=True)
    xx = n * (x @ x)
    beta = np.einsum('g,pgd->d', x, within) / xx
    residual = within - x[None, :, None] * beta
    cluster_scores = np.einsum('g,pgd->pd', x, residual)
    correction = n / (n - 1) * (n * k - 1) / (n * k - n - 1)
    se = np.sqrt(correction * np.sum(cluster_scores ** 2, axis=0)) / xx
    # Avoid floating-point artefacts for exactly flat or deterministic trends.
    tolerance = 100 * np.finfo(float).eps * np.maximum(1, np.max(np.abs(within), axis=(0, 1)))
    se = np.where(se < tolerance, 0., se)
    beta = np.where(np.abs(beta) < tolerance, 0., beta)
    statistic = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    statistic = np.where((se == 0) & (beta != 0), np.where(beta > 0, np.inf, -np.inf), statistic)
    p = student_t.sf(statistic, df=n - 1)
    p = np.where((se == 0) & (beta == 0), 1., p)
    margin = student_t.ppf(.975, df=n - 1) * se
    return beta, se, statistic, p, beta - margin, beta + margin


def frontier_analysis(cube, models, categories, resamples, bootstraps, seed, alpha):
    rng = np.random.default_rng(seed)
    observed, p, effect, metadata = omnibus_permutation(cube, resamples, rng)
    q = false_discovery_control(p, method='bh')
    boot = bootstrap_means(cube, bootstraps, rng)
    means = cube.mean(axis=0)
    pairs = list(combinations(range(len(models)), 2))
    differences = np.concatenate([cube[:, a, :] - cube[:, b, :] for a, b in pairs], axis=1)
    paired_means, paired_p = paired_permutation(differences, resamples, rng)
    paired_q = false_discovery_control(paired_p, method='bh')
    summary, pairwise = [], []
    for j, category in enumerate(categories):
        summary.append({'dimension': category, 'unit': unit(category), 'n_questions': len(cube),
                        'model_ss': float(observed[j]), 'within_question_effect_fraction': float(effect[j]),
                        'p_value': float(p[j]), 'q_value': float(q[j]), 'significant': bool(q[j] < alpha),
                        'mean_range': float(np.ptp(means[:, j]))})
    for pair, (a, b) in enumerate(pairs):
        for j, category in enumerate(categories):
            index = pair * len(categories) + j
            low, high = np.quantile(boot[:, a, j] - boot[:, b, j], (.025, .975))
            sd = float(np.std(differences[:, index], ddof=1))
            delta = float(paired_means[index])
            pairwise.append({'dimension': category, 'unit': unit(category), 'model_a': models[a],
                             'model_b': models[b], 'n_questions': len(cube),
                             'mean_a': float(means[a, j]), 'mean_b': float(means[b, j]),
                             'mean_difference_a_minus_b': delta,
                             'ci95_low': float(low), 'ci95_high': float(high),
                             'paired_cohen_dz': delta / sd if sd > 0 else None,
                             'p_value': float(paired_p[index]), 'q_value': float(paired_q[index]),
                             'significant': bool(paired_q[index] < alpha),
                             'omnibus_significant': bool(q[j] < alpha)})
    return summary, pairwise, boot, metadata


def trend_analysis(cube, models, categories, releases, bootstraps, seed, alpha):
    # Models arrive in generation order; calendar gaps never enter the statistic.
    beta, se, statistic, p, low, high = generation_regression(cube)
    q = false_discovery_control(p, method='bh')
    boot = bootstrap_means(cube, bootstraps, np.random.default_rng(seed))
    summary = []
    for j, c in enumerate(categories):
        summary.append({'dimension': c, 'unit': unit(c), 'n_questions': len(cube),
                        'n_models': len(models), 'slope_per_generation': float(beta[j]),
                        'clustered_se': float(se[j]), 't_statistic': float(statistic[j]) if np.isfinite(statistic[j]) else None,
                        'n_observations': cube.shape[0] * cube.shape[1], 'n_clusters': len(cube),
                        'df_inference': len(cube) - 1,
                        'slope_ci95_low': float(low[j]), 'slope_ci95_high': float(high[j]),
                        'alternative': 'greater', 'p_value': float(p[j]),
                        'q_value': float(q[j]), 'significant': bool(q[j] < alpha and beta[j] > 0),
                        'direction': 'increase' if beta[j] > 0 else ('decrease' if beta[j] < 0 else 'flat'),
                        'earliest_mean': float(cube[:, 0, j].mean()),
                        'latest_mean': float(cube[:, -1, j].mean()),
                        'latest_minus_earliest': float((cube[:, -1, j] - cube[:, 0, j]).mean())})
    return summary, boot, {'method': 'OLS with prompt fixed effects', 'alternative': 'greater',
                          'formula': 'score ~ generation + C(prompt)',
                          'standard_errors': 'CR1 clustered by prompt',
                          'df_inference': len(cube) - 1, 'n_parameters': len(cube) + 1,
                          'null_hypothesis': 'generation coefficient <= 0',
                          'generation_positions': list(range(1, len(models) + 1)),
                          'calendar_spacing_used': False,
                          'analysis_status': 'Revised exploratory analysis after inspecting earlier results'}


def write_csv(path, rows, fieldnames=None):
    if not rows and not fieldnames:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_rows(cube, boot, models, categories, cohort, releases):
    bounds = np.quantile(boot, (.025, .975), axis=0)
    return [{'cohort': cohort, 'model': m, 'release_date': releases[m]['date'], 'dimension': c,
             'unit': unit(c), 'n_questions': len(cube), 'mean': float(cube[:, i, j].mean()),
             'response_sd': float(cube[:, i, j].std(ddof=1)),
             'ci95_low': float(bounds[0, i, j]), 'ci95_high': float(bounds[1, i, j])}
            for i, m in enumerate(models) for j, c in enumerate(categories)]


def frontier_pairs(pairwise, category):
    """Return the three comparisons in the same order as the model axis."""
    lookup = {(r['model_a'], r['model_b']): r for r in pairwise if r['dimension'] == category}
    return [lookup[pair] for pair in combinations(FRONTIER, 2)]


def frontier_pair_labels(pairwise, category):
    labels = ('Astra–Opus', 'Astra–Gemini', 'Opus–Gemini')
    return '\n'.join(f"{label}: q={r['q_value']:.3g}" + (' *' if r['significant'] else '')
                     for label, r in zip(labels, frontier_pairs(pairwise, category)))


def plot_results(output, frontier, pairwise, trends, mean_table, models, releases, expected_gpt, alpha):
    # Keep plotting cache in the writable output tree.
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    def save(fig, name):
        fig.savefig(output / f'{name}.png', dpi=160, bbox_inches='tight')
        fig.savefig(output / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)
    lookup = {(r['cohort'], r['model'], r['dimension']): r for r in mean_table}
    category_order = sorted(frontier, key=lambda r: min(p['q_value'] for p in frontier_pairs(pairwise, r['dimension'])))
    # Overview pages keep every dimension readable instead of one oversized chart.
    names = []
    for start in range(0, len(category_order), 40):
        rows = category_order[start:start + 40]
        fig, ax = plt.subplots(figsize=(10, max(4, len(rows) * .24 + 2)))
        matrix = np.array([[np.sign(p['mean_difference_a_minus_b']) * min(6, -math.log10(max(p['q_value'], 1e-12)))
                            for p in pairwise if p['dimension'] == r['dimension']] for r in rows])
        image = ax.imshow(matrix, cmap='RdBu_r', vmin=-6, vmax=6, aspect='auto')
        ax.set_yticks(range(len(rows)), [r['dimension'] for r in rows])
        pairs = list(combinations(FRONTIER, 2))
        ax.set_xticks(range(3), [f"{releases[a]['label']}\nminus {releases[b]['label']}" for a, b in pairs])
        for i, r in enumerate(rows):
            ps = [p for p in pairwise if p['dimension'] == r['dimension']]
            for j, p in enumerate(ps):
                ax.text(j, i, f"{p['q_value']:.3g}" + (' *' if p['significant'] else ''), ha='center', va='center',
                        color='white' if abs(matrix[i, j]) > 3 else '#222', fontsize=8)
        ax.set_title(f'Frontier differences • dimensions {start + 1}–{start + len(rows)}', pad=15)
        fig.colorbar(image, ax=ax, label='Signed −log10(BH-adjusted p); red = first model higher', shrink=.7)
        fig.text(.02, .01, f'Cells show pairwise q; * means q < {alpha:g}. BH correction across all 3 × {len(frontier)} tests. Color shows evidence, not effect size.', fontsize=9)
        fig.tight_layout(rect=(0, .04, 1, 1))
        name = f'frontier_significance_{start // 40 + 1:02d}'
        names.append(name + '.png')
        save(fig, name)
    # Raw-unit means across equally spaced generations, including every output field.
    top_frontier = [r for r in category_order if any(p['significant'] for p in frontier_pairs(pairwise, r['dimension']))][:12] or category_order[:12]
    ordered_trends = sorted(trends, key=lambda r: (r['q_value'], -r['slope_per_generation']))
    top_trends = [r for r in ordered_trends if r['significant']][:12] or ordered_trends[:12]
    for kind, ordered, selected in (('frontier', category_order, top_frontier),
                                    ('gpt', ordered_trends, top_trends)):
        page_names = []
        markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', 'p', '<', '>')
        def page(rows):
            columns, height = 3, math.ceil(len(rows) / 3)
            fig, axes = plt.subplots(height, columns, figsize=(16, height * (3.9 if kind == 'frontier' else 3.1) + 1.1), squeeze=False)
            for ax, r in zip(axes.flat, rows):
                c = r['dimension']
                chosen = FRONTIER if kind == 'frontier' else models
                cells = [lookup[(kind, m, c)] for m in chosen]
                values = np.array([v['mean'] for v in cells])
                low = np.array([v['ci95_low'] for v in cells])
                high = np.array([v['ci95_high'] for v in cells])
                if kind == 'frontier':
                    x = np.arange(3)
                    for j, color in enumerate(('#356bb0', '#b56b3a', '#25866f')):
                        ax.errorbar(j, values[j], yerr=[[max(0, values[j] - low[j])], [max(0, high[j] - values[j])]],
                                    fmt='o', color=color, capsize=4)
                    ax.set_xticks(x, ['Astra', 'Opus 5.5', 'Gemini 3.8'])
                else:
                    x = np.arange(1, len(chosen) + 1)
                    ax.errorbar(x, values, yerr=np.maximum(0, np.array([values - low, high - values])),
                                fmt='-', color='#356bb0', capsize=3, linewidth=1)
                    for j, m in enumerate(chosen):
                        ax.plot(x[j], values[j], marker=markers[j % len(markers)], color='#356bb0', markersize=5)
                    ax.set_xticks(x)
                    ax.set_xlabel('GPT generation position')
                    ax.text(.03, .94, f"Slope {r['slope_per_generation']:+.3f}", transform=ax.transAxes,
                            va='top', fontsize=9)
                if kind == 'frontier':
                    ax.set_title(c + '\n' + frontier_pair_labels(pairwise, c), fontsize=10)
                else:
                    ax.set_title(f"{c} • q={r['q_value']:.3g}" + (' *' if r['significant'] else ''), fontsize=11)
                ax.set_ylabel('Mean ' + ('% of words' if unit(c) == 'percentage points' else unit(c)))
                ax.grid(axis='y', alpha=.2)
            for ax in list(axes.flat)[len(rows):]:
                ax.axis('off')
            count = cells[0]['n_questions']
            fig.suptitle(('Frontier model means' if kind == 'frontier' else 'GPT means across model generations')
                         + f' • {count} matched questions', fontsize=16)
            if kind == 'gpt':
                handles = [Line2D([], [], marker=markers[j % len(markers)], color='#356bb0', linestyle='none',
                                  label=releases[m]['label']) for j, m in enumerate(models)]
                fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .955),
                           ncol=6 if len(models) > 8 else 4, frameon=False, fontsize=9)
            fig.text(.02, .012, 'Bars: pointwise 95% bootstrap intervals over paired questions; not multiplicity-adjusted. '
                     + (f'q: two-sided paired sign-flip tests; BH across all 3 × {len(frontier)} comparisons. *: pairwise q < {alpha:g}.' if kind == 'frontier' else
                        'q: one-sided prompt-clustered regression t-test for an upward trend.'), fontsize=9)
            fig.tight_layout(rect=(0, .045, 1, .90 if kind == 'gpt' else .94))
            return fig
        save(page(selected), 'frontier_top_dimensions' if kind == 'frontier' else 'gpt_release_trends')
        with PdfPages(output / f'{kind}_all_dimensions.pdf') as pdf:
            for start in range(0, len(ordered), 12):
                fig = page(ordered[start:start + 12])
                name = f'{kind}_dimensions_{start // 12 + 1:02d}.png'
                fig.savefig(output / name, dpi=140, bbox_inches='tight')
                page_names.append(name)
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)
        names.extend(page_names)
    # Regression slopes and pointwise prompt-clustered t intervals (native units).
    for start in range(0, len(ordered_trends), 40):
        rows = ordered_trends[start:start + 40]
        fig, ax = plt.subplots(figsize=(11, max(4, len(rows) * .26 + 1.8)))
        for i, r in enumerate(rows):
            point = r['slope_per_generation']
            low, high = r['slope_ci95_low'], r['slope_ci95_high']
            color = '#b45336' if r['significant'] else '#9ca3af'
            ax.plot([low, high], [i, i], color=color, linewidth=2)
            ax.plot(point, i, 'o', color=color, markersize=4)
        ax.set_yticks(range(len(rows)), [r['dimension'] + (' *' if r['significant'] else '') for r in rows])
        ax.invert_yaxis()
        ax.axvline(0, color='#555', linewidth=1)
        ax.set_xlabel('Slope (generation order versus model mean)')
        ax.set_title('GPT upward generation trends • * means BH-adjusted p < ' + str(alpha))
        ax.grid(axis='x', alpha=.2)
        fig.tight_layout()
        name = f'gpt_slope_overview_{start // 40 + 1:02d}'
        names.append(name + '.png')
        save(fig, name)
    # Calendar inventory explicitly shows the missing model without inventing scores.
    inventory = sorted(releases, key=lambda m: releases[m]['date'])
    fig, ax = plt.subplots(figsize=(12, 5.8))
    for i, m in enumerate(inventory):
        when = date.fromisoformat(releases[m]['date'])
        missing = m in expected_gpt and m not in models
        color = '#9ca3af' if missing else {'GPT': '#356bb0', 'Claude': '#b56b3a', 'Gemini': '#25866f'}[releases[m]['family']]
        ax.plot(when, i, 'x' if missing else 'o', color=color, markersize=8)
        ax.annotate(when.isoformat() + (' • no usable responses' if missing else ''), (when, i),
                    xytext=(9, 0), textcoords='offset points', va='center', fontsize=9)
    ax.set_yticks(range(len(inventory)), [releases[m]['label'] for m in inventory])
    ax.invert_yaxis()
    ax.set_xlim(date(2022, 12, 1), date(2028, 1, 1))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(axis='x', alpha=.25)
    ax.set_title('Named model families • first public API release', pad=15)
    fig.text(.02, .01, 'Sources and date definition: model_releases.csv and model_releases.json. Family dates differ from resolved snapshot dates.', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, 1))
    save(fig, 'model_release_timeline')
    return names


def write_report(output, report, frontier, pairs, trends, charts):
    f_sig = [r for r in frontier if any(p['significant'] for p in frontier_pairs(pairs, r['dimension']))]
    t_sig = [r for r in trends if r['significant']]
    lines = ['# PRISM300: frontier differences and GPT upward generation trends', '',
             f"**{len(frontier)} LIWC output fields tested.** Frontier: {len(f_sig)} dimensions with a significant pairwise comparison; "
             f"GPT trend: {len(t_sig)} significant dimensions (BH q < {report['alpha']}).", '',
             f"Matched questions: frontier **{len(report['frontier']['question_ids'])}**; "
             f"GPT **{len(report['gpt']['question_ids'])}** across **{len(report['gpt']['models'])} models**.", '',
             f"Source: {report['provenance']['source']}. No provider requests or Firebase writes.", '']
    for m in report['gpt']['excluded_models']:
        lines += [f'**Missing model: `{m}` has no eligible responses and is excluded from the trend.**', '']
    lines += ['![Frontier differences](frontier_top_dimensions.png)', '',
              '![GPT release trends](gpt_release_trends.png)', '',
              '![Model releases](model_release_timeline.png)', '',
              '[Every frontier dimension](frontier_all_dimensions.pdf) · [Every GPT dimension](gpt_all_dimensions.pdf)', '',
              '[Frontier tests](frontier_omnibus.csv) · [Which model pairs differ](frontier_pairwise.csv) · '
              '[GPT trend tests](gpt_trends.csv) · [Means and intervals](model_means.csv)', '',
              '## Significant frontier pairwise comparisons', '',
              *[f"- {label}: " + (', '.join(r['dimension'] for r in pairs if r['model_a'] == a and r['model_b'] == b and r['significant']) or 'None.')
                for (a, b), label in zip(combinations(FRONTIER, 2), ('Astra–Opus', 'Astra–Gemini', 'Opus–Gemini'))], '',
              '## Significant GPT trends', '',
              '**Increasing:** ' + (', '.join(r['dimension'] for r in t_sig if r['direction'] == 'increase') or 'None.'), '',
              '**Decreasing:** ' + (', '.join(r['dimension'] for r in t_sig if r['direction'] == 'decrease') or 'None.'), '',
              '## How to read this analysis', '',
              'Frontier: mean-based omnibus model-label permutations within each question, followed by '
              'two-sided paired mean-difference sign-flip tests for all three pairs. The null requires '
              'exchangeability of the model labels within questions. Question pairs are never broken. '
              'Figures report all three pairwise q-values for each dimension, with BH adjustment across all '
              '354 pairwise tests and no omnibus significance gate. Omnibus results remain supplementary in the CSV.', '',
              f'GPT: text-level OLS, score = prompt fixed effect + beta × generation (1–{len(report["gpt"]["models"])}). '
              'Prompt fixed effects account for baseline differences across prompts. CR1 standard errors are clustered '
              'by prompt, with the finite-sample factor G/(G−1) × (N−1)/(N−K), where K includes all prompt effects '
              'and the generation slope. One-sided Student t tests (G−1 degrees of freedom) test H0: beta ≤ 0 '
              'against H1: beta > 0. Calendar spacing is ignored. A positive slope is an average linear increase, '
              'not necessarily an increase at each generation. This is a revised exploratory analysis.', '',
              'BH correction is applied separately to all frontier omnibus tests, all frontier pairwise '
              'tests (three × all fields, without selecting dimensions first), and all GPT trend tests. '
              'These are exploratory FDR results; correlated/nested LIWC fields are not independent discoveries. '
              'BH assumes independent or appropriately positively dependent tests.', '',
              'Mean and pairwise-difference intervals are pointwise 95% percentile bootstrap intervals over whole prompts. '
              'Regression slope intervals are two-sided 95% clustered t intervals; significance uses the one-sided test '
              'and BH adjustment, so interval inclusion of zero need not agree with adjusted significance. '
              'All intervals are conditional on the selected models and are not multiplicity-adjusted.', '',
              'All numeric LIWC output fields are included: category percentages, summary indices, WC (words), '
              'and WPS (words/sentence). Percentage categories implement the linguistic-style hypothesis; '
              'counts and summary indices are supplementary outcomes, not percentages. Effects use native units; counts are not labelled percentages. '
              'Failed, truncated, filtered, unscored, mismatched and invalid responses are excluded. '
              'Frontier and GPT use separate complete matched cohorts, identical across fields within each cohort.', '',
              'Release dates refer to named model families, not necessarily the collected snapshots. '
              'Architecture, training, reasoning and sampling settings also vary. This observational experiment '
              'does not establish that time causes change, and one response per prompt does not estimate '
              'within-model generation variability.', '',
              'Method references: [paired permutation tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) '
              'and [clustered regression inference](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html) '
              'and [FDR correction](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html).', '',
              '[Exclusions and provenance](analysis_report.json) · [Release-date sources](model_releases.csv)', '',
              '## All chart pages', '']
    lines.extend(f'- [{name}]({name})' for name in charts)
    (output / 'analysis_details.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpt6-extension', action='store_true', help='Analyze original and GPT-6 extension models')
    parser.add_argument('--collection', default=experiment.COLLECTION)
    parser.add_argument('--source', choices=('local', 'firebase'), default='local')
    parser.add_argument('--refresh', action='store_true', help='Refresh Firebase snapshot; requires --source firebase')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--releases', type=Path, default=RELEASE_FILE)
    parser.add_argument('--permutations', type=int, default=19999)
    parser.add_argument('--bootstraps', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=20261011)
    parser.add_argument('--alpha', type=float, default=.05)
    args = parser.parse_args(argv)
    if args.permutations < 99 or args.bootstraps < 100 or not 0 < args.alpha < 1:
        parser.error('Need permutations >=99, bootstraps >=100 and 0 < alpha < 1')
    if args.refresh and args.source != 'firebase':
        parser.error('--refresh requires --source firebase')
    io.validate_document_id(args.collection)
    root = io.BATCH_ROOT / 'temporal' / args.collection
    manifest_path = root / (experiment.EXTENSION_MANIFEST if args.gpt6_extension else 'manifest.json')
    manifest = json.loads(manifest_path.read_text())
    if manifest['collection'] != args.collection:
        raise ValueError('Manifest collection mismatch')
    analysis_root = OUTPUT_ROOT / 'temporal' / args.collection
    original_output = (analysis_root / manifest['run_id']).resolve()
    default_output = analysis_root / experiment.EXTENSION_OUTPUT if args.gpt6_extension else original_output
    output = (args.output_dir or default_output).resolve()
    if args.gpt6_extension:
        if output == original_output:
            parser.error('Use a separate output directory for the GPT-6 extension')
        tilt_reference = original_output / 'chart_summary.json'
        if not tilt_reference.is_file() or 'tilt_index_reference' not in json.loads(tilt_reference.read_text()):
            raise ValueError('The original report must have a saved TILT Index reference')
    output.mkdir(parents=True, exist_ok=True)
    release_config = json.loads(args.releases.read_text())
    releases = release_config['models']
    if set(manifest['models']) - releases.keys():
        raise ValueError('Missing sourced release dates for experiment models')
    releases = {m: releases[m] for m in manifest['models']}
    for m, release in releases.items():
        date.fromisoformat(release['date'])
        if not release.get('source'):
            raise ValueError(f'Missing release source for {m}')
    if args.source == 'local':
        rows, provenance = load_local(manifest, root)
    else:
        cache = output / f"firebase_snapshot_{scoring.digest(manifest)[:16]}.json"
        if cache.exists() and not args.refresh:
            snapshot = json.loads(cache.read_text())
        else:
            questions = {m: [q['id'] for q in manifest['questions']] for m in manifest['models']}
            db = io.connect_firestore()
            snapshot = {'collection': manifest['collection'], 'run_id': manifest['run_id'],
                        'manifest_hash': scoring.digest(manifest), 'project': db.project,
                        'fetched_at': datetime.now(timezone.utc).isoformat(),
                        'rows': fetch_snapshot(db, manifest['collection'], manifest['run_id'], questions)}
            scoring.save_json(cache, snapshot)
        if snapshot['manifest_hash'] != scoring.digest(manifest):
            raise ValueError('Firebase snapshot manifest mismatch')
        rows = snapshot['rows']
        provenance = {'source': 'firebase_snapshot', 'file': str(cache),
                      'project': snapshot['project'], 'fetched_at': snapshot['fetched_at']}
    active_rows, active_manifest = analysis_inputs(rows, manifest, ANALYSIS_EXCLUDED_MODELS)
    valid, categories, exclusions = eligible(active_rows, active_manifest)
    require_replacement_scores(valid, active_manifest)
    if args.gpt6_extension:
        question_ids = {q['id'] for q in manifest['questions']}
        incomplete = [m for m in active_manifest['models'] if set(valid[m]) != question_ids]
        if incomplete:
            raise ValueError('Need all 300 scored PRISM responses per model: ' + ', '.join(incomplete))
    releases = {m: releases[m] for m in active_manifest['models']}
    expected_gpt = [m for m in active_manifest['models'] if m.startswith('gpt-')]
    gpt = sorted([m for m in expected_gpt if valid[m]], key=lambda m: releases[m]['date'])
    excluded = [m for m in expected_gpt if not valid[m]]
    if len(gpt) < 3 or any(not valid[m] for m in FRONTIER):
        raise ValueError('Need all three frontier models and at least three eligible GPT versions')
    f_cube, f_ids = matched_cube(valid, FRONTIER, categories)
    g_cube, g_ids = matched_cube(valid, gpt, categories)
    print(f'{len(categories)} fields; frontier n={len(f_ids)}; GPT n={len(g_ids)} across {len(gpt)} versions.')
    if excluded:
        print('Excluded GPT models with no usable responses:', ', '.join(excluded))
    print('Testing frontier differences with paired permutations...')
    frontier, pairwise, f_boot, f_meta = frontier_analysis(f_cube, FRONTIER, categories,
        args.permutations, args.bootstraps, args.seed, args.alpha)
    print('Testing GPT generation slopes with prompt fixed effects and prompt-clustered standard errors...')
    trends, g_boot, g_meta = trend_analysis(g_cube, gpt, categories, releases,
        args.bootstraps, args.seed + 1, args.alpha)
    means = mean_rows(f_cube, f_boot, FRONTIER, categories, 'frontier', releases)
    means += mean_rows(g_cube, g_boot, gpt, categories, 'gpt', releases)
    summaries = {m: dict(Counter(v['reason'] for v in reasons)) for m, reasons in exclusions.items()}
    resolved = {m: dict(Counter((row['data'] or {}).get('model') or '(not returned)' for row in rows
                               if row['model'] == m and row['data'])) for m in active_manifest['models']}
    report = {'collection': args.collection, 'run_id': manifest['run_id'], 'created_at': datetime.now(timezone.utc).isoformat(),
              'alpha': args.alpha, 'seed': args.seed, 'bootstraps': args.bootstraps,
              'manifest': str(manifest_path.resolve()), 'manifest_hash': scoring.digest(manifest),
              'data_hash': scoring.digest(rows), 'provenance': provenance,
              'analysis_excluded_models': ANALYSIS_EXCLUDED_MODELS,
              'categories': categories, 'units': {c: unit(c) for c in categories},
              'release_date_definition': release_config['date_definition'], 'release_dates': releases,
              'resolved_response_models': resolved, 'exclusion_counts': summaries, 'exclusions': exclusions,
              'valid_before_matching': {m: len(v) for m, v in valid.items()},
              'frontier': {'models': list(FRONTIER), 'question_ids': f_ids, **f_meta,
                           'significant_dimensions': [r['dimension'] for r in frontier if r['significant']],
                           'figure_inference': 'pairwise q-values; no omnibus gate',
                           'pairwise_significant_dimensions': sorted({r['dimension'] for r in pairwise if r['significant']}),
                           'significant_pairwise_comparisons': sum(r['significant'] for r in pairwise)},
              'gpt': {'models': gpt, 'excluded_models': excluded, 'question_ids': g_ids, **g_meta,
                      'significant_dimensions': [r['dimension'] for r in trends if r['significant']]},
              'multiple_testing': {'method': 'Benjamini-Hochberg', 'frontier_omnibus_tests': len(categories),
                                  'frontier_pairwise_tests': len(pairwise), 'gpt_trend_tests': len(categories)}}
    if args.gpt6_extension:
        report['tilt_reference'] = str(tilt_reference)
    scoring.save_json(output / 'analysis_report.json', report)
    scoring.save_json(output / 'model_releases.json', {**release_config, 'models': releases})
    for name, table in (('frontier_omnibus', frontier), ('frontier_pairwise', pairwise), ('gpt_trends', trends),
                        ('model_means', means)):
        write_csv(output / f'{name}.csv', table)
        if name != 'model_means':
            write_csv(output / f'{name}_significant.csv', [r for r in table if r['significant']], list(table[0]))
    write_csv(output / 'model_releases.csv',
        [{'model': m, 'date': releases[m]['date'], 'label': releases[m]['label'], 'family': releases[m]['family'],
          'source': releases[m]['source'], 'note': releases[m].get('note', ''),
          'eligible_responses': len(valid[m]), 'included_in_gpt_trend': m in gpt,
          'resolved_response_models': json.dumps(resolved[m], sort_keys=True)} for m in active_manifest['models']])
    print('Rendering charts for every dimension...')
    charts = plot_results(output, frontier, pairwise, trends, means, gpt, releases, expected_gpt, args.alpha)
    write_report(output, report, frontier, pairwise, trends, charts)
    from analysis.gpt_models.plot_summary import build
    build(output, report, valid, frontier, trends, means, pairwise)
    print(f"Done: {len(report['frontier']['pairwise_significant_dimensions'])} fields with significant frontier pairs; "
          f"{len(report['gpt']['significant_dimensions'])} GPT trends. Open {output / 'report.md'}")
    return report


if __name__ == '__main__':
    main()
