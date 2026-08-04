"""Fit action-duration models on a chronological split of platform records."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_INPUT = HERE / "time_history.json"
DEFAULT_OUTPUT = HERE / "artifacts" / "revision" / "duration_fit.json"


def portable_path(path):
    """Prefer a repository-relative path in generated evidence metadata."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def lognormal_parameters(values):
    values = np.asarray(values, dtype=float)
    logs = np.log(np.maximum(values, 1e-9))
    return {
        "log_mu": float(np.mean(logs)),
        "log_sigma": float(max(np.std(logs, ddof=1), 1e-6)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "cv": float(np.std(values, ddof=1) / np.mean(values)),
        "count": int(len(values)),
    }


def lognormal_nll(values, log_mu, log_sigma):
    values = np.maximum(np.asarray(values, dtype=float), 1e-9)
    z = (np.log(values) - log_mu) / log_sigma
    terms = (np.log(values) + math.log(log_sigma)
             + 0.5 * math.log(2.0 * math.pi) + 0.5 * z ** 2)
    return float(np.mean(terms))


def split_by_action(records, fraction=0.70):
    train, test = [], []
    for action in sorted({row["action"] for row in records}):
        rows = sorted(
            (row for row in records if row["action"] == action),
            key=lambda row: row["timestamp"],
        )
        cut = max(1, min(len(rows) - 1, int(math.floor(len(rows) * fraction))))
        train.extend(rows[:cut])
        test.extend(rows[cut:])
    return train, test


def fit_models(records):
    nav = [row for row in records
           if row["action"] == "navigate" and row["distance"] > 0]
    speed = float(np.median([
        row["distance"] / row["duration"] for row in nav
    ]))
    nav_factor = [
        row["duration"] / (row["distance"] / speed) for row in nav
    ]
    models = {
        "navigate_factor": lognormal_parameters(nav_factor),
        "grab_seconds": lognormal_parameters([
            row["duration"] for row in records if row["action"] == "grab"
        ]),
        "place_seconds": lognormal_parameters([
            row["duration"] for row in records if row["action"] == "place"
        ]),
    }
    models["navigation_speed_mps"] = speed
    return models


def evaluate(models, records):
    grouped = {"navigate_factor": [], "grab_seconds": [], "place_seconds": []}
    speed = models["navigation_speed_mps"]
    predictions = []
    actuals = []
    for row in records:
        if row["action"] == "navigate" and row["distance"] > 0:
            key = "navigate_factor"
            value = row["duration"] / (row["distance"] / speed)
            prediction = row["distance"] / speed * models[key]["mean"]
        elif row["action"] == "grab":
            key = "grab_seconds"
            value = row["duration"]
            prediction = models[key]["mean"]
        elif row["action"] == "place":
            key = "place_seconds"
            value = row["duration"]
            prediction = models[key]["mean"]
        else:
            continue
        grouped[key].append(value)
        predictions.append(prediction)
        actuals.append(row["duration"])

    diagnostics = {}
    for key, values in grouped.items():
        model = models[key]
        diagnostics[key] = {
            "count": len(values),
            "nll": lognormal_nll(
                values, model["log_mu"], model["log_sigma"]),
            "observed_mean": float(np.mean(values)),
        }
    residual = np.asarray(predictions) - np.asarray(actuals)
    diagnostics["duration_prediction"] = {
        "count": len(actuals),
        "mae_seconds": float(np.mean(np.abs(residual))),
        "rmse_seconds": float(np.sqrt(np.mean(residual ** 2))),
        "mean_error_seconds": float(np.mean(residual)),
    }
    return diagnostics


def run(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT):
    with Path(input_path).open(encoding="utf-8") as handle:
        records = json.load(handle)["records"]
    train, test = split_by_action(records)
    models = fit_models(train)
    result = {
        "evidence_type": "chronological_action_stratified_holdout",
        "source": portable_path(input_path),
        "record_count": len(records),
        "train_count": len(train),
        "test_count": len(test),
        "split_fraction": 0.70,
        "models": models,
        "train_diagnostics": evaluate(models, train),
        "test_diagnostics": evaluate(models, test),
        "limitations": [
            "The records are simulator-platform action logs, not physical trials.",
            "Only seven placement records are available.",
            "The split estimates transfer over time, not across independent sites.",
        ],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.input, args.output)
    print(json.dumps({
        "train_count": result["train_count"],
        "test_count": result["test_count"],
        "speed_mps": result["models"]["navigation_speed_mps"],
        "test_metrics": result["test_diagnostics"]["duration_prediction"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
