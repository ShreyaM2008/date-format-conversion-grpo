"""Compare base vs. fine-tuned held-out results: summary bars and reward distribution.

Usage:
    python scripts/plot_comparison.py --base logs/eval_qwen_base.json \
        --tuned logs/eval_qwen_finetuned.json --outdir figures
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BASE_COLOR, TUNED_COLOR = '#257de0', '#f47230'
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'


def input_type(prompt):
    if re.search('[A-Za-z]', prompt):
        return 'Written month'
    year = re.split('[/-]', prompt)[-1]
    return 'Numeric, 2-digit year' if len(year) == 2 else 'Numeric, 4-digit year'


def load(path):
    df = pd.DataFrame(json.loads(Path(path).read_text())['details'])
    df['exact'] = df['predicted'] == df['expected']
    df['type'] = df['prompt'].map(input_type)
    return df


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_color(GRID)
    ax.spines['bottom'].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def paired_bars(ax, labels, base_vals, tuned_vals, fmt):
    x = range(len(labels))
    w = 0.36
    for offset, vals, color, name in ((-w / 2 - 0.01, base_vals, BASE_COLOR, 'Base'),
                                      (w / 2 + 0.01, tuned_vals, TUNED_COLOR, 'Fine-tuned')):
        bars = ax.bar([i + offset for i in x], vals, w, color=color, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, fmt(v),
                    ha='center', va='bottom', fontsize=9, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    style(ax)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='logs/eval_qwen_base.json')
    p.add_argument('--tuned', default='logs/eval_qwen_finetuned.json')
    p.add_argument('--outdir', default='figures')
    args = p.parse_args()
    base, tuned = load(args.base), load(args.tuned)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(base)

    # 1. Summary comparison: overall metrics + exact match by input type.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [2, 3]})
    paired_bars(ax1, ['Average reward', 'Exact match'],
                [base['reward'].mean(), base['exact'].mean()],
                [tuned['reward'].mean(), tuned['exact'].mean()],
                lambda v: f'{v:.2f}')
    ax1.set_ylim(0, 1.1)
    ax1.set_title(f'Overall ({n} held-out dates)', color=TEXT, fontsize=11)

    order = ['Written month', 'Numeric, 4-digit year', 'Numeric, 2-digit year']
    counts = base['type'].value_counts()
    labels = [f'{t}\n(n={counts.get(t, 0)})' for t in order]
    paired_bars(ax2, labels,
                [base.loc[base['type'] == t, 'exact'].mean() for t in order],
                [tuned.loc[tuned['type'] == t, 'exact'].mean() for t in order],
                lambda v: f'{v:.0%}')
    ax2.set_ylim(0, 1.1)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.set_title('Exact match by input type', color=TEXT, fontsize=11)
    fig.suptitle('Base vs. GRPO fine-tuned Qwen2.5-0.5B-Instruct on held-out dates',
                 color=TEXT, fontsize=12, x=0.01, ha='left')
    handles, names = ax1.get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / 'comparison.png', dpi=150)

    # 2. Reward distribution: how many held-out dates got each reward value.
    levels = sorted(set(base['reward']) | set(tuned['reward']))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    paired_bars(ax, [f'{v:g}' for v in levels],
                [(base['reward'] == v).sum() for v in levels],
                [(tuned['reward'] == v).sum() for v in levels],
                lambda v: f'{v}')
    ax.set_xlabel('Reward per held-out date', color=TEXT)
    ax.set_ylabel('Number of dates', color=TEXT)
    ax.set_ylim(0, max(base['exact'].sum(), tuned['exact'].sum()) * 1.12)
    ax.set_title('Reward distribution on held-out dates', color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / 'reward_distribution.png', dpi=150)
    print('saved', out / 'comparison.png', 'and', out / 'reward_distribution.png')


if __name__ == '__main__':
    main()
