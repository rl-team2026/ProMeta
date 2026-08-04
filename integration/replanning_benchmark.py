"""Monte Carlo stress test for probabilistic execution monitoring.

The benchmark samples actual action times independently from fitted log-normal
distributions while the monitor reasons with Gaussian moments.  Deadlines are
generated before sampling actual durations, so reported completion rates are
empirical outcomes rather than normal-CDF values printed as results.
"""

import argparse
import itertools
import json
import math
import os
from dataclasses import dataclass
from typing import List

import numpy as np

from time_predictor import TimePredictor


ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'artifacts', 'revision')
HISTORY_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'time_history.json')


@dataclass(frozen=True)
class SimTask:
    task_id: int
    mean: float
    std: float
    deadline: float
    priority: int
    spatial_rank: float


def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def lognormal_parameters(mean: float, std: float):
    variance = std * std
    sigma2 = math.log(1.0 + variance / max(mean * mean, 1e-9))
    return math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)


def fitted_macro_moments(history_path: str):
    predictor = TimePredictor(history_path)
    nav_mean, nav_std = predictor.predict_duration(
        'navigate', 'unknown', 'unknown', distance=5.0)
    grab_mean, grab_std = predictor.predict_duration('grab', 'bar', 'bar')
    place_mean, place_std = predictor.predict_duration(
        'place', 'unknown', 'unknown')
    mean = nav_mean + grab_mean + place_mean
    std = math.sqrt(nav_std ** 2 + grab_std ** 2 + place_std ** 2)
    return {
        'mean': mean,
        'std': std,
        'components': {
            'navigate_5m': [nav_mean, nav_std],
            'grab': [grab_mean, grab_std],
            'place': [place_mean, place_std],
        },
        'history_records': len(predictor._all_records),
    }


def sequence_probabilities(order: List[int], tasks: List[SimTask],
                           elapsed: float):
    cumulative_mean = 0.0
    cumulative_var = 0.0
    probabilities = {}
    for task_id in order:
        task = tasks[task_id]
        cumulative_mean += task.mean
        cumulative_var += task.std ** 2
        z_value = ((task.deadline - elapsed - cumulative_mean)
                   / max(math.sqrt(cumulative_var), 1e-9))
        probabilities[task_id] = normal_cdf(z_value)
    return probabilities


def deterministic_violates(order: List[int], tasks: List[SimTask],
                           elapsed: float):
    expected = elapsed
    for task_id in order:
        expected += tasks[task_id].mean
        if expected > tasks[task_id].deadline:
            return True
    return False


def best_deterministic_order(order: List[int], tasks: List[SimTask],
                             elapsed: float):
    def score(candidate):
        expected = elapsed
        feasible_priority = 0
        feasible_count = 0
        total_lateness = 0.0
        for task_id in candidate:
            expected += tasks[task_id].mean
            if expected <= tasks[task_id].deadline:
                feasible_priority += tasks[task_id].priority
                feasible_count += 1
            total_lateness += max(0.0, expected - tasks[task_id].deadline)
        return feasible_priority, feasible_count, -total_lateness

    return list(max(itertools.permutations(order), key=score))


def best_probabilistic_order(order: List[int], tasks: List[SimTask],
                             elapsed: float):
    def score(candidate):
        probabilities = sequence_probabilities(candidate, tasks, elapsed)
        expected_priority = sum(
            tasks[task_id].priority * probabilities[task_id]
            for task_id in candidate)
        expected_count = sum(probabilities.values())
        return expected_priority, expected_count

    return list(max(itertools.permutations(order), key=score))


def simulate_policy(method: str, tasks: List[SimTask],
                    actual_durations: np.ndarray):
    remaining = [task.task_id for task in sorted(
        tasks, key=lambda item: item.spatial_rank)]
    elapsed = 0.0
    replans = 0
    cancelled = []
    outcomes = {}
    predictions = []

    while remaining:
        previous = list(remaining)
        if method == 'deterministic' and deterministic_violates(
                remaining, tasks, elapsed):
            remaining = best_deterministic_order(remaining, tasks, elapsed)
        elif method in ('probabilistic', 'probabilistic_cancel'):
            probabilities = sequence_probabilities(remaining, tasks, elapsed)
            if min(probabilities.values()) < 0.7:
                remaining = best_probabilistic_order(
                    remaining, tasks, elapsed)

            if method == 'probabilistic_cancel' and len(remaining) > 1:
                probabilities = sequence_probabilities(remaining, tasks, elapsed)
                while min(probabilities.values()) < 0.3 and len(remaining) > 1:
                    removable = min(
                        remaining,
                        key=lambda task_id: (
                            tasks[task_id].priority,
                            -tasks[task_id].mean,
                            -tasks[task_id].deadline),
                    )
                    remaining.remove(removable)
                    cancelled.append(removable)
                    probabilities = sequence_probabilities(
                        remaining, tasks, elapsed)

        if remaining != previous:
            replans += 1

        probabilities = sequence_probabilities(remaining, tasks, elapsed)
        next_task = remaining.pop(0)
        predictions.append((probabilities[next_task], next_task))
        elapsed += float(actual_durations[next_task])
        outcomes[next_task] = elapsed <= tasks[next_task].deadline

    completed_priority = sum(
        tasks[task_id].priority for task_id in outcomes)
    on_time_priority = sum(
        tasks[task_id].priority
        for task_id, on_time in outcomes.items() if on_time)
    total_priority = sum(task.priority for task in tasks)
    return {
        'mission_on_time': bool(outcomes) and all(outcomes.values()),
        'tasks_on_time': sum(outcomes.values()),
        'tasks_completed': len(outcomes),
        'task_count': len(tasks),
        'utility': completed_priority / total_priority,
        'on_time_utility': on_time_priority / total_priority,
        'elapsed': elapsed,
        'replans': replans,
        'cancelled': len(cancelled),
        'predictions': predictions,
        'outcomes': outcomes,
    }


def calibration_metrics(probabilities, outcomes, bins: int = 10):
    probabilities = np.asarray(probabilities, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    brier = float(np.mean((probabilities - outcomes) ** 2))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = ((probabilities >= lower) &
                  (probabilities < upper if upper < 1.0
                   else probabilities <= upper))
        if np.any(in_bin):
            ece += (np.mean(in_bin)
                    * abs(np.mean(probabilities[in_bin])
                          - np.mean(outcomes[in_bin])))
    return {'brier': brier, 'ece': float(ece), 'count': len(outcomes)}


def run_benchmark(missions: int, seed: int, history_path: str):
    rng = np.random.default_rng(seed)
    macro = fitted_macro_moments(history_path)
    methods = ['no_replan', 'deterministic', 'probabilistic',
               'probabilistic_cancel']
    results = {method: [] for method in methods}

    for mission_id in range(missions):
        task_count = int(rng.integers(3, 6))
        task_parameters = []
        for task_id in range(task_count):
            scale = float(rng.uniform(0.65, 1.35))
            mean = macro['mean'] * scale
            std = max(macro['std'] * scale * rng.uniform(0.8, 1.25),
                      mean * 0.1)
            task_parameters.append({
                'task_id': task_id,
                'mean': mean,
                'std': std,
                'priority': int(rng.integers(1, 4)),
                'spatial_rank': float(rng.random()),
            })

        cumulative_mean = 0.0
        deadlines = {}
        for params in sorted(task_parameters,
                             key=lambda item: item['spatial_rank']):
            cumulative_mean += params['mean']
            deadlines[params['task_id']] = (
                cumulative_mean * float(rng.uniform(0.9, 1.35)))

        tasks = []
        for params in task_parameters:
            tasks.append(SimTask(
                task_id=params['task_id'],
                mean=params['mean'],
                std=params['std'],
                deadline=deadlines[params['task_id']],
                priority=params['priority'],
                spatial_rank=params['spatial_rank'],
            ))

        actual = np.zeros(task_count, dtype=float)
        for task in tasks:
            log_mean, log_std = lognormal_parameters(task.mean, task.std)
            actual[task.task_id] = rng.lognormal(log_mean, log_std)
            if rng.random() < 0.15:
                actual[task.task_id] *= float(rng.uniform(1.2, 1.8))

        for method in methods:
            result = simulate_policy(method, tasks, actual)
            result['mission_id'] = mission_id
            results[method].append(result)

    summary = {}
    for method, rows in results.items():
        task_total = sum(row['task_count'] for row in rows)
        completed_total = sum(row['tasks_completed'] for row in rows)
        prediction_values = []
        outcome_values = []
        for row in rows:
            for probability, task_id in row['predictions']:
                prediction_values.append(probability)
                outcome_values.append(float(row['outcomes'][task_id]))
        summary[method] = {
            'mission_on_time_rate': float(np.mean([
                row['mission_on_time'] for row in rows])),
            'task_on_time_rate': (
                sum(row['tasks_on_time'] for row in rows)
                / max(completed_total, 1)),
            'completion_rate': completed_total / task_total,
            'priority_weighted_utility': float(np.mean([
                row['utility'] for row in rows])),
            'on_time_priority_utility': float(np.mean([
                row['on_time_utility'] for row in rows])),
            'mean_replans': float(np.mean([
                row['replans'] for row in rows])),
            'mean_cancelled': float(np.mean([
                row['cancelled'] for row in rows])),
            'calibration': calibration_metrics(
                prediction_values, outcome_values),
        }

    return {
        'metadata': {
            'missions': missions,
            'seed': seed,
            'evidence_type': 'controlled_monte_carlo_stress_test',
            'actual_distribution': 'lognormal_with_15pct_delay_disturbance',
            'monitor_distribution': 'normal_moment_approximation',
            'macro_time_model': macro,
        },
        'summary': summary,
        'missions': results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--missions', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=20260720)
    parser.add_argument('--history', default=HISTORY_PATH)
    args = parser.parse_args()

    output = run_benchmark(args.missions, args.seed, args.history)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    output_path = os.path.join(ARTIFACT_DIR, 'replanning_benchmark.json')
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(output, handle, indent=2, ensure_ascii=True)
    print(json.dumps(output['summary'], indent=2))
    print(f'Benchmark written to {output_path}')


if __name__ == '__main__':
    main()
