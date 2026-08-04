"""Create publication tables and figures for the scalable benchmark."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "artifacts" / "revision" / "scalable_benchmark.json"
DEFAULT_FIT = HERE / "artifacts" / "revision" / "duration_fit.json"
DEFAULT_OUTPUT = HERE / "artifacts" / "revision" / "scalable_analysis"
LABELS = {"prometa": "ProMeta", "robust": "Robust RH",
          "saa": "Scenario SAA", "spatial": "Spatial-2", "edf": "EDF-2"}
COLORS = {"prometa": "#C43C39", "robust": "#4C78A8",
          "saa": "#59A14F", "spatial": "#7F7F7F", "edf": "#F28E2B"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def write_csv(path, rows):
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scalability_figure(data, output):
    rows = data["scalability"]
    series = {}
    for policy in ("prometa", "robust", "saa"):
        x, runtime, memory = [], [], []
        for size in data["metadata"]["sizes"]:
            selected = [row for row in rows
                        if row["policy"] == policy and row["size"] == size]
            x.append(size)
            runtime.append(np.median([row["planning_ms_mean"]
                                      for row in selected]))
            memory.append(np.median([row["peak_memory_kib"]
                                     for row in selected]))
        series[policy] = (x, runtime, memory)

    panels = (
        ("scalability_time.pdf", 1, "Planning time (ms, log scale)"),
        ("scalability_memory.pdf", 2, "Peak Python allocation (KiB)"),
    )
    for filename, value_index, _ylabel in panels:
        fig, ax = plt.subplots(figsize=(3.5, 2.7))
        for policy in ("prometa", "robust", "saa"):
            values = series[policy]
            ax.plot(values[0], values[value_index], marker="o",
                    linewidth=1.5, label=LABELS[policy],
                    color=COLORS[policy])
        if value_index == 1:
            ax.set_yscale("log")
        ax.set_xlabel("Released orders")
        ax.grid(axis="y", color="#D1D5DB", linewidth=0.6, alpha=0.7)
        ax.legend(frameon=False, ncol=3, loc="upper center",
                  bbox_to_anchor=(0.5, 1.20), columnspacing=0.9,
                  handlelength=1.6)
        fig.tight_layout(pad=0.7)
        fig.savefig(output / filename, bbox_inches="tight")
        plt.close(fig)


def quality_map_figure(data, output):
    exact = data["exact_quality_summary"]
    maps = [row["map"] for row in exact]
    gap = [row["priority_gap_pct"] for row in exact]
    map_rows = data["map_summary"]
    policies = ("spatial", "edf", "robust", "saa", "prometa")
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.bar(maps, gap, color="#4C78A8", width=0.62)
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.6, alpha=0.7)
    fig.tight_layout(pad=0.7)
    fig.savefig(output / "quality_exact_gap.pdf", bbox_inches="tight")
    plt.close(fig)

    x = np.arange(len(maps))
    width = 0.15
    fig, ax = plt.subplots(figsize=(3.65, 2.75))
    for index, policy in enumerate(policies):
        values = [100.0 * next(
            row["priority_utility"] for row in map_rows
            if row["map"] == map_name and row["policy"] == policy)
                  for map_name in maps]
        ax.bar(x + (index - 2) * width, values, width,
               label=LABELS[policy], color=COLORS[policy])
    ax.set_xticks(x, maps)
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.27), columnspacing=0.8,
              handlelength=1.2)
    fig.tight_layout(pad=0.7)
    fig.savefig(output / "quality_map_transfer.pdf", bbox_inches="tight")
    plt.close(fig)


def sensitivity_figure(data, output):
    rows = data["sensitivity_summary"]
    reference = next(row for row in rows if row["factor"] == "reference")
    factors = ("alpha", "cv", "capacity", "deadline", "release", "bias")
    labels, utility_delta, distance_delta = [], [], []
    label_templates = {
        "alpha": lambda value: rf"Update $\alpha={value:g}$",
        "cv": lambda value: rf"CV $={value:g}$",
        "capacity": lambda value: rf"Capacity $C={value:g}$",
        "deadline": lambda value: rf"Deadline $\times {value:g}$",
        "release": lambda value: rf"Release window $\times {value:g}$",
        "bias": lambda value: rf"Prediction scale $\times {value:g}$",
    }
    for factor in factors:
        for row in rows:
            if row["factor"] != factor:
                continue
            labels.append(label_templates[factor](row["value"]))
            utility_delta.append(100.0 * (
                row["priority_utility"] - reference["priority_utility"]))
            distance_delta.append(100.0 * (
                row["distance"] / reference["distance"] - 1.0))
    y = np.arange(len(labels))
    panels = (
        ("sensitivity_utility.pdf", utility_delta,
         "Priority-utility change (points)",
         ["#59A14F" if value >= 0 else "#C43C39"
          for value in utility_delta]),
        ("sensitivity_distance.pdf", distance_delta,
         "Travel-distance change (%)",
         ["#4C78A8" if value <= 0 else "#F28E2B"
          for value in distance_delta]),
    )
    for filename, values, _xlabel, colors in panels:
        fig, ax = plt.subplots(figsize=(3.55, 4.05))
        ax.barh(y, values, color=colors)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.axvline(0.0, color="#4B5563", linewidth=0.8)
        ax.grid(axis="x", color="#D1D5DB", linewidth=0.6, alpha=0.7)
        ax.tick_params(axis="y", labelsize=8.5)
        fig.tight_layout(pad=0.7)
        fig.savefig(output / filename, bbox_inches="tight")
        plt.close(fig)


def create_latex_summary(data, fit, output):
    scale = [row for row in data["scalability_summary"]
             if row["policy"] == "prometa" and row["size"] == 50]
    exact = data["exact_quality_summary"]
    maps = data["map_summary"]
    lines = [
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Map & ProMeta 50-task time (ms) & Exact gap (\%) & Utility (\%) \\",
        r"\midrule",
    ]
    for map_name in ("Cafe", "C101", "R101", "RC101"):
        scale_row = next(row for row in scale if row["map"] == map_name)
        exact_row = next(row for row in exact if row["map"] == map_name)
        map_row = next(row for row in maps
                       if row["map"] == map_name and row["policy"] == "prometa")
        lines.append(
            f"{map_name} & {scale_row['planning_ms_mean']:.1f} & "
            f"{exact_row['priority_gap_pct']:.2f} & "
            f"{100 * map_row['priority_utility']:.2f} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (output / "scalable_summary.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "duration_train_count": fit["train_count"],
        "duration_test_count": fit["test_count"],
        "duration_test_mae_seconds": fit["test_diagnostics"]
        ["duration_prediction"]["mae_seconds"],
        "mean_exact_priority_gap_pct": float(np.mean([
            row["priority_gap_pct"] for row in exact])),
        "max_50_task_prometa_ms": max(
            row["planning_ms_mean"] for row in scale),
    }
    (output / "headline_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


def run(input_path, fit_path, output):
    style()
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    fit = json.loads(Path(fit_path).read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "scalability_summary.csv",
              data["scalability_summary"])
    write_csv(output / "exact_quality_summary.csv",
              data["exact_quality_summary"])
    write_csv(output / "map_summary.csv", data["map_summary"])
    write_csv(output / "sensitivity_summary.csv",
              data["sensitivity_summary"])
    scalability_figure(data, output)
    quality_map_figure(data, output)
    sensitivity_figure(data, output)
    create_latex_summary(data, fit, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--duration-fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.input, args.duration_fit, args.output)
    print(f"Analysis written to {args.output}")


if __name__ == "__main__":
    main()
