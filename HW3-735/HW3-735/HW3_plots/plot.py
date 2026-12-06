#!/usr/bin/env python3
"""CSCE 735 HW3 Q2 plots. Usage: python plot.py Results_1.txt"""
import argparse
import csv
import re
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HEADER = re.compile(r'^=+\s*k=(\d+)\s+q=(\d+)\s+threads=(\d+)\s*=+', re.I)
STRASSEN = re.compile(r"Strassen's\s*\(s\)\s*=\s*([\d.]+)", re.I)
STANDARD = re.compile(r'Standard\s*=\s*([\d.]+)\s*s?\b', re.I)


def parse_results(path):
    records = {}
    active = None
    for line_no, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        match = HEADER.search(line)
        if match:
            active = tuple(map(int, match.groups()))
            continue
        if active is None:
            continue
        match = STRASSEN.search(line)
        if not match:
            continue
        k, q, threads = active
        standard_match = STANDARD.search(line)
        key = (k, q, threads)
        if key in records:
            print(f'Warning: duplicate k={k}, q={q}, threads={threads} at line {line_no}; keeping latest')
        records[key] = {
            'k': k, 'q': q, 'threads': threads,
            'strassen_s': float(match.group(1)),
            'standard_s': float(standard_match.group(1)) if standard_match else None,
        }
        active = None
    if not records:
        raise ValueError(f'No timing records found in {path}')
    return records


def save_plot(fig, out, filename):
    fig.tight_layout()
    fig.savefig(out / filename, dpi=220, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='One results text file')
    args = parser.parse_args()
    rows = parse_results(args.results)
    out = args.results.parent / 'hw3_plots'
    out.mkdir(parents=True, exist_ok=True)

    ks = sorted({k for k, _, _ in rows})
    thread_counts = sorted({t for _, _, t in rows})
    parallel_threads = max(thread_counts)
    if parallel_threads == 1:
        raise ValueError('No multithread measurements were found')

    # Comparison must use the SAME k AND q. Do not invent single-thread data.
    paired = {}
    for (k, q, t), record in rows.items():
        if t != parallel_threads or (k, q, 1) not in rows:
            continue
        serial = rows[(k, q, 1)]['strassen_s']
        parallel = record['strassen_s']
        if serial <= 0 or parallel <= 0:
            continue
        speedup = serial / parallel
        paired[(k, q)] = {'speedup': speedup, 'efficiency': speedup / parallel_threads * 100}

    # 1. For every k, runtime vs ALL q, including points missing a serial counterpart.
    for k in ks:
        fig, ax = plt.subplots(figsize=(9, 5.2))
        for t in thread_counts:
            series = sorted((q, v['strassen_s']) for (kk, q, tt), v in rows.items()
                            if kk == k and tt == t)
            if series:
                ax.plot([q for q, _ in series], [s for _, s in series],
                        marker='o', linewidth=2, label=f'Strassen ({t} thread' + ('s)' if t > 1 else ')'))
        # Standard multiplication is independent of q. If numeric samples exist, show
        # them on their measured q coordinates only; never manufacture values.
        for t in thread_counts:
            series = sorted((q, v['standard_s']) for (kk, q, tt), v in rows.items()
                            if kk == k and tt == t and v['standard_s'] is not None)
            if series:
                ax.plot([q for q, _ in series], [s for _, s in series],
                        marker='s', linestyle='--', label=f'Standard ({t} threads)')
        q_values = sorted({q for kk, q, _ in rows if kk == k})
        ax.set_xticks(q_values, [f'{q}\n({2**q})' for q in q_values])
        ax.set_xlabel('q (leaf matrix size = 2^q)')
        ax.set_ylabel('Execution time (seconds)')
        ax.set_title(f'Runtime vs leaf size | k={k}, matrix={2**k} x {2**k}')
        ax.grid(True, alpha=.3)
        ax.legend()
        save_plot(fig, out, f'runtime_k{k}.png')

    # 2. Speedup vs q, matched pairs only.
    for metric, ylabel, suffix in [('speedup', 'Speedup (T1 / Tp)', 'speedup'),
                                   ('efficiency', 'Parallel efficiency (%)', 'efficiency')]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for k in ks:
            pairs = sorted((q, vals[metric]) for (kk, q), vals in paired.items() if kk == k)
            if pairs:
                ax.plot([q for q, _ in pairs], [y for _, y in pairs],
                        marker='o', linewidth=2, label=f'k={k} (n={2**k})')
        if metric == 'speedup':
            ax.axhline(parallel_threads, color='grey', linestyle=':', alpha=.7,
                       label=f'Ideal speedup ({parallel_threads})')
        else:
            ax.axhline(100, color='grey', linestyle=':', alpha=.7, label='Ideal efficiency (100%)')
        all_q = sorted({q for _, q, _ in rows})
        ax.set_xticks(all_q, [f'{q}\n({2**q})' for q in all_q])
        ax.set_xlabel('q (leaf matrix size = 2^q)')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} vs leaf size | {parallel_threads} threads')
        ax.grid(True, alpha=.3)
        ax.legend()
        save_plot(fig, out, f'{suffix}_vs_q.png')

    # 3. Best matched-pair speedup for each k and fastest measured parallel q.
    if paired:
        best_speedup = []
        for k in ks:
            choices = [(q, d['speedup']) for (kk, q), d in paired.items() if kk == k]
            if choices:
                q, sp = max(choices, key=lambda v: v[1])
                best_speedup.append((k, q, sp))
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.plot([k for k, _, _ in best_speedup], [s for _, _, s in best_speedup], marker='o', linewidth=2)
        for k, q, s in best_speedup:
            ax.annotate(f'q={q}', (k, s), xytext=(0, 8), textcoords='offset points', ha='center')
        ax.axhline(parallel_threads, color='grey', linestyle=':', label='Ideal speedup')
        ax.set_xticks(ks)
        ax.set_xlabel('k (matrix dimension = 2^k)')
        ax.set_ylabel('Maximum measured speedup (matched q)')
        ax.set_title('Best speedup vs matrix size')
        ax.grid(True, alpha=.3)
        ax.legend()
        save_plot(fig, out, 'best_speedup_vs_k.png')

    fastest = []
    for k in ks:
        choices = [(q, r['strassen_s']) for (kk, q, t), r in rows.items()
                   if kk == k and t == parallel_threads]
        if choices:
            q, tsec = min(choices, key=lambda v: v[1])
            fastest.append((k, q, tsec))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot([k for k, _, _ in fastest], [t for _, _, t in fastest], marker='o', linewidth=2)
    for k, q, tsec in fastest:
        ax.annotate(f'q={q}', (k, tsec), xytext=(0, 8), textcoords='offset points', ha='center')
    ax.set_yscale('log')
    ax.set_xticks(ks)
    ax.set_xlabel('k (matrix dimension = 2^k)')
    ax.set_ylabel(f'Fastest {parallel_threads}-thread Strassen time (s, log scale)')
    ax.set_title('Best parallel runtime vs matrix size')
    ax.grid(True, alpha=.3)
    save_plot(fig, out, 'best_parallel_runtime_vs_k.png')

    # Full auditable CSV; leave unmatched metrics blank.
    with (out / 'measurements.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['k', 'q', 'leaf_size', 'threads', 'strassen_s', 'standard_s',
                         'speedup_vs_1_thread', 'efficiency_percent'])
        for (k, q, t), row in sorted(rows.items()):
            metric = paired.get((k, q), {}) if t == parallel_threads else {}
            writer.writerow([k, q, 2**q, t, row['strassen_s'],
                             '' if row['standard_s'] is None else row['standard_s'],
                             metric.get('speedup', ''), metric.get('efficiency', '')])

    print(f'Parsed {len(rows)} records; {len(paired)} matched serial/parallel pairs.')
    print(f'Parallel thread count: {parallel_threads}')
    print(f'Plots and CSV saved to: {out}')
    if not any(r['standard_s'] is not None for r in rows.values()):
        print('NOTE: Standard multiplication times are not numeric in this file; standard curves cannot be drawn.')
    unmatched = [(k, q) for (k, q, t) in sorted(rows) if t == parallel_threads and (k, q) not in paired]
    if unmatched:
        print(f'NOTE: No 1-thread baseline for {len(unmatched)} (k,q) combinations: {unmatched}')
    for k, q, tsec in fastest:
        print(f'k={k}: fastest parallel time = {tsec:.4f}s at q={q}')


if __name__ == '__main__':
    main()
