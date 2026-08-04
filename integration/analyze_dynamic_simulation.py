"""Analyze and visualize the dynamic ProMeta simulation benchmark."""

import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(
    HERE, 'artifacts', 'revision', 'dynamic_simulation_benchmark.json')
DEFAULT_OUTPUT = os.path.join(HERE, 'artifacts', 'revision', 'dynamic_analysis')

METHOD_LABELS = {
    'fcfs_single': 'FCFS-1',
    'spatial_greedy': 'Spatial-2',
    'edf': 'EDF-2',
    'deterministic_rh': 'Det. RH',
    'deterministic_adaptive': 'Det. RH + update',
    'prometa_fixed': 'ProMeta, no update',
    'prometa': 'ProMeta',
    'prometa_single': 'ProMeta, C=1',
}
REGIME_LABELS = {
    'nominal': 'Nominal',
    'heavy_load': 'Heavy\nload',
    'navigation_shift': 'Navigation\nshift',
    'service_shift': 'Service\nshift',
    'blocked_route': 'Blocked\nroute',
    'mixed_shift': 'Mixed\nshift',
}
COLORS = {
    'spatial_greedy': '#4C78A8',
    'edf': '#F28E2B',
    'deterministic_adaptive': '#7F7F7F',
    'prometa_fixed': '#59A14F',
    'prometa': '#C43C39',
    'prometa_single': '#B07AA1',
}


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def rank_biserial(proposed, baseline, larger_is_better=True):
    differences = np.asarray(proposed, dtype=float) - np.asarray(
        baseline, dtype=float)
    if not larger_is_better:
        differences = -differences
    nonzero = differences[~np.isclose(differences, 0.0)]
    if not len(nonzero):
        return 0.0
    return float((np.sum(nonzero > 0) - np.sum(nonzero < 0)) / len(nonzero))


def add_corrected_tests(data):
    comparisons = data['pooled_paired_comparisons']
    keys = []
    p_values = []
    for baseline, metrics in comparisons.items():
        for metric, row in metrics.items():
            keys.append((baseline, metric))
            p_values.append(row['wilcoxon_one_sided_p'])
    adjusted = holm_adjust(p_values)

    records = data['records']
    pooled = {method: [] for method in data['metadata']['policies']}
    for regime in records.values():
        for method, rows in regime['policies'].items():
            pooled[method].extend(rows)
    larger_is_better = {
        'task_on_time_rate': True,
        'on_time_priority_utility': True,
        'distance': False,
    }
    for (baseline, metric), adjusted_p in zip(keys, adjusted):
        comparisons[baseline][metric]['holm_p'] = adjusted_p
        comparisons[baseline][metric]['rank_biserial'] = rank_biserial(
            [row[metric] for row in pooled['prometa']],
            [row[metric] for row in pooled[baseline]],
            larger_is_better[metric],
        )


def write_csv(data, output_dir):
    path = os.path.join(output_dir, 'dynamic_summary.csv')
    fields = [
        'regime', 'method', 'missions', 'task_on_time_rate',
        'priority_utility_mean', 'priority_utility_ci95', 'distance_mean',
        'distance_ci95', 'elapsed_mean', 'brier', 'ece', 'nll',
    ]
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for regime, methods in data['summary_by_regime'].items():
            for method, row in methods.items():
                writer.writerow({
                    'regime': regime,
                    'method': method,
                    'missions': row['missions'],
                    'task_on_time_rate': row['task_on_time_rate'],
                    'priority_utility_mean': row[
                        'on_time_priority_utility']['mean'],
                    'priority_utility_ci95': row[
                        'on_time_priority_utility']['ci95'],
                    'distance_mean': row['distance']['mean'],
                    'distance_ci95': row['distance']['ci95'],
                    'elapsed_mean': row['elapsed_time']['mean'],
                    'brier': row['calibration']['brier'],
                    'ece': row['calibration']['ece'],
                    'nll': row['calibration']['nll'],
                })
    return path


def write_latex_table(data, output_dir):
    selected = [
        'fcfs_single', 'spatial_greedy', 'edf',
        'deterministic_adaptive', 'prometa_fixed', 'prometa',
    ]
    pooled = data['pooled_summary']
    path = os.path.join(output_dir, 'dynamic_pooled_table.tex')
    lines = [
        r'\begin{tabular}{lcccc}',
        r'\toprule',
        r'Method & On-time (\%) & Priority utility (\%) & Distance (m) & ECE \\',
        r'\midrule',
    ]
    best_on_time = max(pooled[item]['task_on_time_rate'] for item in selected)
    best_utility = max(
        pooled[item]['on_time_priority_utility']['mean'] for item in selected)
    best_distance = min(pooled[item]['distance']['mean'] for item in selected)
    best_ece = min(pooled[item]['calibration']['ece'] for item in selected)
    for method in selected:
        row = pooled[method]
        on_time = row['task_on_time_rate']
        utility = row['on_time_priority_utility']['mean']
        distance_value = row['distance']['mean']
        ece = row['calibration']['ece']
        values = [
            f'{100 * on_time:.2f}',
            f'{100 * utility:.2f}',
            f'{distance_value:.2f}',
            f'{ece:.3f}',
        ]
        if math.isclose(on_time, best_on_time):
            values[0] = r'\textbf{' + values[0] + '}'
        if math.isclose(utility, best_utility):
            values[1] = r'\textbf{' + values[1] + '}'
        if math.isclose(distance_value, best_distance):
            values[2] = r'\textbf{' + values[2] + '}'
        if math.isclose(ece, best_ece):
            values[3] = r'\textbf{' + values[3] + '}'
        lines.append(
            f"{METHOD_LABELS[method]} & " + ' & '.join(values) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    with open(path, 'w', encoding='ascii') as handle:
        handle.write('\n'.join(lines) + '\n')
    return path


def style_axes(axis):
    axis.grid(axis='y', color='#D9D9D9', linewidth=0.7, alpha=0.8)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.tick_params(labelsize=10)


def plot_regime_utility(data, output_dir):
    methods = [
        'spatial_greedy', 'edf', 'deterministic_adaptive',
        'prometa_fixed', 'prometa',
    ]
    regimes = list(data['summary_by_regime'])
    x_values = np.arange(len(regimes))
    figure, axis = plt.subplots(figsize=(7.2, 3.5))
    markers = ['o', 's', '^', 'D', 'P']
    for method, marker in zip(methods, markers):
        values = [100.0 * data['summary_by_regime'][regime][method][
            'on_time_priority_utility']['mean'] for regime in regimes]
        axis.plot(
            x_values, values, label=METHOD_LABELS[method],
            color=COLORS[method], marker=marker, markersize=5.5,
            linewidth=1.8,
        )
    axis.set_xticks(x_values)
    axis.set_xticklabels([REGIME_LABELS[item] for item in regimes])
    axis.set_ylim(0, 100)
    style_axes(axis)
    axis.legend(
        ncol=3, frameon=False, fontsize=9, loc='upper center',
        bbox_to_anchor=(0.5, 1.17), columnspacing=1.2,
    )
    figure.tight_layout(pad=0.6)
    path = os.path.join(output_dir, 'dynamic_priority_utility.pdf')
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)
    return path


def plot_calibration(data, output_dir):
    figure, axis = plt.subplots(figsize=(4.4, 3.5))
    axis.plot([0, 1], [0, 1], linestyle='--', color='#777777',
              linewidth=1.2, label='Perfect calibration')
    for method, marker in [('prometa_fixed', 's'), ('prometa', 'o')]:
        bins = data['pooled_summary'][method]['calibration']['bins']
        axis.plot(
            [row['confidence'] for row in bins],
            [row['accuracy'] for row in bins],
            marker=marker, markersize=5.5, linewidth=1.8,
            color=COLORS[method], label=METHOD_LABELS[method],
        )
    axis.set_xlabel('Mean predicted probability', fontsize=11)
    axis.set_ylabel('Observed on-time rate', fontsize=11)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    style_axes(axis)
    axis.legend(frameon=False, fontsize=9, loc='upper left')
    figure.tight_layout(pad=0.6)
    path = os.path.join(output_dir, 'dynamic_calibration.pdf')
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)
    return path


def plot_ablation(data, output_dir):
    methods = [
        'deterministic_adaptive', 'prometa_fixed',
        'prometa_single', 'prometa',
    ]
    pooled = data['pooled_summary']
    labels = [METHOD_LABELS[item] for item in methods]
    utilities = [100.0 * pooled[item]['on_time_priority_utility']['mean']
                 for item in methods]
    distances = [pooled[item]['distance']['mean'] for item in methods]
    colors = [COLORS[item] for item in methods]

    positions = np.arange(len(methods))
    panels = (
        ('dynamic_ablation_utility.pdf', utilities),
        ('dynamic_ablation_distance.pdf', distances),
    )
    for filename, values in panels:
        figure, axis = plt.subplots(figsize=(3.5, 2.55))
        axis.barh(positions, values, color=colors, height=0.66)
        axis.set_xlim(0, max(values) * 1.18)
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.grid(axis='x', color='#D9D9D9', linewidth=0.7, alpha=0.8)
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        axis.tick_params(labelsize=9.5)
        for position, value in zip(positions, values):
            axis.text(value + max(values) * 0.025, position,
                      f'{value:.1f}', ha='left', va='center', fontsize=9.5)
        figure.tight_layout(pad=0.7)
        figure.savefig(os.path.join(output_dir, filename), bbox_inches='tight')
        plt.close(figure)
    return os.path.join(output_dir, panels[0][0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with open(args.input, 'r', encoding='utf-8') as handle:
        data = json.load(handle)
    os.makedirs(args.output_dir, exist_ok=True)
    add_corrected_tests(data)

    compact = {
        'metadata': data['metadata'],
        'summary_by_regime': data['summary_by_regime'],
        'pooled_summary': data['pooled_summary'],
        'pooled_paired_comparisons': data['pooled_paired_comparisons'],
    }
    summary_path = os.path.join(
        args.output_dir, 'dynamic_analysis_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as handle:
        json.dump(compact, handle, indent=2, ensure_ascii=True)

    outputs = [
        summary_path,
        write_csv(data, args.output_dir),
        write_latex_table(data, args.output_dir),
        plot_regime_utility(data, args.output_dir),
        plot_calibration(data, args.output_dir),
        plot_ablation(data, args.output_dir),
    ]
    print('\n'.join(outputs))


if __name__ == '__main__':
    main()
