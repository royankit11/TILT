"""Render the saved leaderboard TILT and intelligence results as vector figures."""

import csv
from pathlib import Path
from model_calling.paths import OUTPUT_ROOT

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as DrawPath
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent
OUTPUT = OUTPUT_ROOT / 'overleaf_figures'
INK = '#202b34'
COLORS = {
    'gpt': '#262b33', 'claude': '#ac583e', 'gemini': '#28804c',
    'mistral': '#bd441d', 'tencent': '#237ca4', 'kimi': '#245bb3',
    'deepseek': '#4945b0',
}
NAMES = {
    'gpt-6.2-sol': 'GPT-6.2 Sol', 'gpt-6.2-astra': 'GPT-6.2 Astra',
    'gpt-6.1-terra': 'GPT-6.1 Terra', 'gpt-6-luna': 'GPT-6 Luna',
    'claude-opus-5-5': 'Claude Opus 5.5', 'claude-fable-5-2': 'Claude Fable 5.2',
    'claude-haiku-5-5': 'Claude Haiku 5.5', 'claude-sonnet-5-5': 'Claude Sonnet 5.5',
    'gemini-4-neon': 'Gemini 4 Neon', 'gemini-4-carbon': 'Gemini 4 Carbon',
    'gemini-4-hydrogen': 'Gemini 4 Hydrogen', 'kimi-k3.1-pro': 'Kimi K3.1 Pro',
    'deepseek-v4.1-flash-1017': 'DeepSeek V4.1 Flash 1017', 'tencent-hy4': 'Tencent Hy4',
    'mistral-large-4': 'Mistral Large 4',
}


def read_rows(name):
    with (SOURCE / name).open(newline='') as handle:
        return list(csv.DictReader(handle))


def color(model):
    return COLORS[model.split('-', 1)[0]]


def style_axis(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color='#ced6dd', linewidth=.55, linestyle=(0, (2, 4)))
    ax.tick_params(length=2.5, width=.55, color='#85929b')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#85929b')
    ax.spines[['bottom', 'left']].set_linewidth(.55)


def ranked_bars(rows):
    rows = sorted(rows, key=lambda row: float(row['tilt_score']), reverse=True)
    fig, ax = plt.subplots(figsize=(7, 2.9), layout='constrained')
    style_axis(ax, 'y')
    for i, row in enumerate(rows):
        height = float(row['tilt_score'])
        left, right = i - .37, i + .37
        radius, rise = .11, 1.6
        vertices = [
            (left, 0), (left, height - rise), (left, height), (left + radius, height),
            (right - radius, height), (right, height), (right, height - rise),
            (right, 0), (left, 0),
        ]
        codes = [
            DrawPath.MOVETO, DrawPath.LINETO, DrawPath.CURVE3, DrawPath.CURVE3,
            DrawPath.LINETO, DrawPath.CURVE3, DrawPath.CURVE3,
            DrawPath.LINETO, DrawPath.CLOSEPOLY,
        ]
        ax.add_patch(PathPatch(DrawPath(vertices, codes), facecolor=color(row['model']),
                               edgecolor='none'))
        low, high = float(row['ci95_low']), float(row['ci95_high'])
        ax.errorbar(i, height, yerr=[[max(0, height - low)], [max(0, high - height)]],
                    fmt='none', ecolor=INK, elinewidth=.7, capsize=2)
        ax.text(i, height * .50, f'{height:.1f}', color='white', ha='center',
                va='center', fontsize=8, fontweight='semibold')
    ax.set_xticks(range(len(rows)), [NAMES[row['model']] for row in rows],
                  rotation=52, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', length=0, pad=5)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set(xlim=(-.57, len(rows) - .43), ylim=(0, max(float(row['ci95_high']) for row in rows) * 1.08), ylabel='TILT score')
    return fig


def intelligence_scatter(rows):
    fig, ax = plt.subplots(figsize=(7, 3.25), layout='constrained')
    style_axis(ax, 'both')
    left_labels = {'claude-opus-5-5', 'gemini-4-hydrogen', 'claude-sonnet-5-5',
                   'claude-fable-5-2', 'gemini-4-neon', 'gpt-6.2-astra'}
    vertical_offsets = {'deepseek-v4.1-flash-1017': 5, 'claude-haiku-5-5': -5,
                        'claude-opus-5-5': 2}
    for row in rows:
        model = row['model']
        x, y = float(row['aa_intelligence_index']), float(row['tilt_score'])
        ax.scatter(x, y, s=28, facecolor=color(model), edgecolor='white', linewidth=.6, zorder=3)
        left = model in left_labels
        ax.annotate(NAMES[model], (x, y),
                    xytext=(-5 if left else 5, vertical_offsets.get(model, 0)),
                    textcoords='offset points', ha='right' if left else 'left',
                    va='center', fontsize=7.2)
    scores = [float(row['tilt_score']) for row in rows]
    padding = (max(scores) - min(scores)) * .12
    ax.set(xlim=(24, 67), ylim=(min(scores) - padding, max(scores) + padding), xlabel='Artificial Analysis Intelligence Index',
           ylabel='TILT score')
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    return fig


def frontier_differences(rows):
    models = ('gpt-6.2-astra', 'gemini-4-neon', 'claude-fable-5-2')
    dimensions = (
        ('affiliation', 'Affiliation'), ('we', 'We'), ('comm', 'Communication'),
        ('polite', 'Politeness'), ('Authentic', 'Authenticity'), ('certitude', 'Certitude'),
    )
    by_model = {row['model']: row for row in rows}
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.8), layout='constrained')
    fig.suptitle('Frontier model differences', fontsize=14)
    for ax, (key, title) in zip(axes.flat, dimensions):
        values = [float(by_model[model][key]) for model in models]
        bars = ax.bar(range(len(models)), values, color=[color(model) for model in models], width=.58)
        ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=8)
        ax.set(title=title, ylim=(0, max(values) * 1.26),
               ylabel='LIWC index points' if key == 'Authentic' else '% of words')
        ax.set_xticks(range(len(models)), ['GPT-6.2 Astra', 'Gemini 4 Neon', 'Fable 5.2'],
                      fontsize=7)
        style_axis(ax, 'y')
    return fig


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.labelcolor': INK,
        'ytick.labelcolor': INK,
    })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for plot, input_name, output_name in (
        (ranked_bars, 'tilt_scores.csv', 'tilt_ranked.pdf'),
        (intelligence_scatter, 'tilt_vs_intelligence.csv', 'tilt_vs_intelligence.pdf'),
    ):
        fig = plot(read_rows(input_name))
        fig.savefig(OUTPUT / output_name)
        fig.savefig((OUTPUT / output_name).with_suffix('.png'), dpi=220)
        plt.close(fig)
    fig = frontier_differences(read_rows('tilt_scores.csv'))
    fig.savefig(OUTPUT / 'frontier_astra_neon_fable.png', dpi=220)
    fig.savefig(OUTPUT / 'frontier_astra_neon_fable.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
