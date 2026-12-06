#!/usr/bin/env python3
"""CSCE 735 HW4 Q2/Q3: generate the six required scalability graphs.

Usage:
    python3 plot_hw4.py
    python3 plot_hw4.py --weak path/to/problem2_weak.csv --strong path/to/problem3_strong.csv
    python3 plot_hw4.py --output my_plots

Without CSV arguments, uses the results pasted in the conversation.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT = {
    'weak': {
        'p': [1, 2, 4, 8, 16, 32, 64],
        'time': [2.315184, 2.397151, 2.491386, 2.597590, 2.652990, 3.008683, 3.271408],
        'speedup': [1.0, 1.98918007, 3.93340655, 7.77040180, 15.65195157, 28.22204666, 53.39763154],
        'efficiency': [1.0, 0.99459004, 0.98335164, 0.97130022, 0.97824697, 0.88193896, 0.83433799],
    },
    'strong': {
        'p': [1, 2, 4, 8, 16, 32, 64],
        'time': [2.315184, 1.170640, 0.598541, 0.302862, 0.156510, 0.086019, 0.063239],
        'speedup': [1.0, 1.97770792, 3.86804580, 7.64435287, 14.79256278, 26.91479789, 36.61006657],
        'efficiency': [1.0, 0.98885396, 0.96701145, 0.95554411, 0.92453517, 0.84108743, 0.57203229],
    },
}


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda r: int(r['p']))
    if not rows:
        raise ValueError(f'No rows in {path}')
    data = {
        'p': [int(r['p']) for r in rows],
        'time': [float(r['parallel_seconds']) for r in rows],
        'speedup': [float(r['speedup']) for r in rows],
        'efficiency': [float(r['efficiency']) for r in rows],
    }
    return data


def plot_series(data, study, metric, output_dir):
    p = data['p']
    names = {'time': 'Execution Time', 'speedup': 'Speedup', 'efficiency': 'Efficiency'}
    ylabel = {'time': 'Execution time (seconds)', 'speedup': 'Speedup', 'efficiency': 'Efficiency'}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(p, data[metric], marker='o', linewidth=1.8, markersize=6, label='Measured')

    if metric == 'speedup':
        ax.plot(p, p, linestyle='--', linewidth=1.3, label='Ideal speedup (p)')
        ax.set_ylim(bottom=0)
    elif metric == 'efficiency':
        ax.axhline(1.0, linestyle='--', linewidth=1.3, label='Ideal efficiency (1.0)')
        ax.set_ylim(0, 1.08)
    else:
        ax.set_ylim(bottom=0)

    # HW4 explicitly requires a logarithmic x-axis, not a logarithmic y-axis.
    ax.set_xscale('log', base=2)
    ax.set_xticks(p)
    ax.set_xticklabels([str(x) for x in p])
    ax.set_xlabel('Number of MPI processes (p, log scale)')
    ax.set_ylabel(ylabel[metric])
    ax.set_title(f'Q{2 if study == "weak" else 3}: {study.capitalize()} Scalability - {names[metric]}')
    ax.grid(True, linestyle=':', alpha=0.5)
    if metric in ('speedup', 'efficiency'):
        ax.legend()
    fig.tight_layout()
    path = output_dir / f'Q{2 if study == "weak" else 3}_{study}_{metric}.png'
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weak', type=Path, help='Q2 CSV from Grace')
    parser.add_argument('--strong', type=Path, help='Q3 CSV from Grace')
    parser.add_argument('--output', type=Path, default=Path('hw4_graphs'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = {
        'weak': read_csv(args.weak) if args.weak else DEFAULT['weak'],
        'strong': read_csv(args.strong) if args.strong else DEFAULT['strong'],
    }
    for study in ('weak', 'strong'):
        for metric in ('time', 'speedup', 'efficiency'):
            plot_series(datasets[study], study, metric, args.output)


if __name__ == '__main__':
    main()
