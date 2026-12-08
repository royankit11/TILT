"""Plot the reported treatment–control contrasts from the user study."""

import argparse
from model_calling.paths import OUTPUT_ROOT
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK = '#182732'
BLUE = '#145a75'

def save(fig, directory, name):
    for ext in ('pdf', 'png'):
        fig.savefig(directory / f'{name}.{ext}', dpi=300)
    plt.close(fig)


def plot_trustworthiness(output):
    # Standard errors and p-values for the control contrasts, from the supplied table.
    contrasts = (
        ('Communication', 7.35, .4417, .0014),
        ('We', 7.04, .4353, .0104),
        ('Affiliation', 6.90, .4353, .0250),
        ('Authenticity', 6.81, .4395, .0437),
        ('Certitude', 6.55, .4395, .1572),
        ('Politeness', 6.59, .4417, .1352),
    )
    treatments, treatment_means, errors, p_values = zip(*contrasts)
    labels = ('Control', *treatments)
    means = (5.92, *treatment_means)
    positions = np.arange(len(labels))
    fig = plt.figure(figsize=(3.35, 3.02), layout='constrained')
    ax, note = fig.subplots(2, 1, gridspec_kw={'height_ratios': [9, 1.45]})
    note.set_axis_off()
    note.text(0, .95, 'Whiskers: ±1 SE of difference vs. control.\n'
              '* p < .05, ** p < .01 (reported p-values).',
              va='top', fontsize=7, transform=note.transAxes)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#dce5e9', linewidth=.55)
    ax.barh(positions, means, height=.62, color=['#566a75'] + [BLUE] * 6)
    ax.errorbar(treatment_means, positions[1:], xerr=errors, fmt='none',
                ecolor=INK, elinewidth=.9, capsize=2.5, zorder=3)
    for position, mean, error, p_value in zip(positions[1:], treatment_means, errors, p_values):
        stars = '**' if p_value < .01 else '*' if p_value < .05 else ''
        ax.text(mean + error + .14, position, stars, va='center', fontweight='bold')
    for position, mean, error in zip(positions, means, (0, *errors)):
        ax.text(mean - error - .17, position, f'{mean:.2f}', ha='right', va='center',
                color='white', fontsize=8)
    ax.set_yticks(positions, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set(xlim=(0, 10), xticks=np.arange(0, 11, 2), xlabel='Mean Trustworthiness Score')
    ax.tick_params(axis='x', length=2.5, width=.6, color='#71848e')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    save(fig, output, 'perceived_trustworthiness')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT_ROOT / 'user_study')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plot_trustworthiness(output)


if __name__ == '__main__':
    main()
