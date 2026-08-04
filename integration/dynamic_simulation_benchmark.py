"""Dynamic event-driven simulation benchmark for ProMeta.

The benchmark evaluates cafe-service scheduling without claiming physical
robot reliability.  Every policy receives the same task releases, deadlines,
priorities, and action-duration realization.  Policies differ only in how
they batch orders and react to observed execution-time shift.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'artifacts', 'revision')

LOCATIONS = ('home', 'bar', 'table1', 'table2', 'table3',
             'table4', 'table5', 'table6')
COORDS = {
    'home': (5.0, -7.0),
    'bar': (2.55, -3.0),
    'table1': (1.35, -5.75),
    'table2': (1.35, -1.85),
    'table3': (1.35, 1.8),
    'table4': (-2.25, 1.8),
    'table5': (-2.25, -1.85),
    'table6': (-2.25, -5.75),
}
NAV_SPEED = 0.3
PLACE_TIME = 3.0
PICKUP_TIME = {'hot': 3.5, 'ice': 4.0}


@dataclass(frozen=True)
class Task:
    task_id: int
    table: int
    cup_type: str
    release: float
    deadline: float
    priority: int

    @property
    def location(self) -> str:
        return f'table{self.table}'


@dataclass(frozen=True)
class Regime:
    name: str
    task_min: int
    task_max: int
    release_window: float
    deadline_low: float
    deadline_high: float
    nav_scale: float
    service_scale: float
    duration_cv: float
    blocked_edge: bool = False


REGIMES = (
    Regime('nominal', 4, 6, 45.0, 32.0, 72.0, 1.0, 1.0, 0.10),
    Regime('heavy_load', 6, 6, 18.0, 24.0, 55.0, 1.0, 1.0, 0.12),
    Regime('navigation_shift', 4, 6, 40.0, 30.0, 68.0,
           1.35, 1.0, 0.14),
    Regime('service_shift', 4, 6, 40.0, 30.0, 68.0,
           1.0, 1.50, 0.14),
    Regime('blocked_route', 4, 6, 35.0, 28.0, 64.0,
           1.10, 1.10, 0.16, True),
    Regime('mixed_shift', 5, 6, 25.0, 24.0, 58.0,
           1.25, 1.35, 0.20),
)

POLICIES = {
    'fcfs_single': {'kind': 'fcfs', 'capacity': 1, 'adaptive': False},
    'spatial_greedy': {'kind': 'spatial', 'capacity': 2, 'adaptive': False},
    'edf': {'kind': 'edf', 'capacity': 2, 'adaptive': False},
    'deterministic_rh': {
        'kind': 'deterministic', 'capacity': 2, 'adaptive': False},
    'deterministic_adaptive': {
        'kind': 'deterministic', 'capacity': 2, 'adaptive': True},
    'prometa_fixed': {
        'kind': 'probabilistic', 'capacity': 2, 'adaptive': False},
    'prometa': {
        'kind': 'probabilistic', 'capacity': 2, 'adaptive': True},
    'prometa_single': {
        'kind': 'probabilistic', 'capacity': 1, 'adaptive': True},
}


def distance(source: str, target: str) -> float:
    sx, sy = COORDS[source]
    tx, ty = COORDS[target]
    return math.hypot(sx - tx, sy - ty)


def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def stable_seed(*parts) -> int:
    payload = '|'.join(map(str, parts)).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')


def lognormal_factor(rng: np.random.Generator, scale: float,
                     coefficient_of_variation: float) -> float:
    sigma2 = math.log(1.0 + coefficient_of_variation ** 2)
    return float(scale * rng.lognormal(-0.5 * sigma2, math.sqrt(sigma2)))


class DurationRealization:
    """Policy-independent action durations for one mission."""

    def __init__(self, regime: Regime, seed: int, task_count: int):
        rng = np.random.default_rng(seed)
        self.nav_factors = {}
        for source in LOCATIONS:
            for target in LOCATIONS:
                if source == target:
                    continue
                self.nav_factors[(source, target)] = lognormal_factor(
                    rng, regime.nav_scale, regime.duration_cv)
        self.pickup_factors = [lognormal_factor(
            rng, regime.service_scale, regime.duration_cv)
            for _ in range(task_count)]
        self.place_factors = [lognormal_factor(
            rng, regime.service_scale, regime.duration_cv)
            for _ in range(task_count)]
        self.blocked_pair = None
        if regime.blocked_edge:
            table = int(rng.integers(1, 7))
            self.blocked_pair = frozenset(('bar', f'table{table}'))

    def nav(self, source: str, target: str) -> float:
        base = distance(source, target) / NAV_SPEED
        factor = self.nav_factors[(source, target)]
        if self.blocked_pair == frozenset((source, target)):
            factor *= 2.2
        return base * factor

    def pickup(self, task: Task) -> float:
        return PICKUP_TIME[task.cup_type] * self.pickup_factors[task.task_id]

    def place(self, task: Task) -> float:
        return PLACE_TIME * self.place_factors[task.task_id]


class DurationModel:
    """Online first-moment model with separate navigation/service scales."""

    def __init__(self, adaptive: bool, alpha: float = 0.30,
                 coefficient_of_variation: float = 0.18):
        self.adaptive = adaptive
        self.alpha = alpha
        self.cv = coefficient_of_variation
        self.nav_scale = 1.0
        self.service_scale = 1.0

    def nav(self, source: str, target: str) -> Tuple[float, float]:
        mean = distance(source, target) / NAV_SPEED * self.nav_scale
        return mean, max(mean * self.cv, 0.25)

    def pickup(self, task: Task) -> Tuple[float, float]:
        mean = PICKUP_TIME[task.cup_type] * self.service_scale
        return mean, max(mean * self.cv, 0.20)

    def place(self, _task: Task) -> Tuple[float, float]:
        mean = PLACE_TIME * self.service_scale
        return mean, max(mean * self.cv, 0.20)

    def observe(self, action_type: str, nominal: float, actual: float):
        if not self.adaptive or nominal <= 0:
            return
        ratio = float(np.clip(actual / nominal, 0.50, 3.00))
        if action_type == 'nav':
            self.nav_scale = ((1.0 - self.alpha) * self.nav_scale
                              + self.alpha * ratio)
        else:
            self.service_scale = ((1.0 - self.alpha) * self.service_scale
                                  + self.alpha * ratio)


@lru_cache(maxsize=None)
def enumerate_plans(task_ids: Tuple[int, ...], capacity: int):
    """Enumerate ordered trips, each containing at most ``capacity`` tasks."""
    if not task_ids:
        return ((),)
    plans = []
    max_batch = min(capacity, len(task_ids))
    for batch_size in range(1, max_batch + 1):
        for selected in itertools.combinations(task_ids, batch_size):
            remaining = tuple(item for item in task_ids if item not in selected)
            for ordered_batch in itertools.permutations(selected):
                for suffix in enumerate_plans(remaining, capacity):
                    plans.append((ordered_batch,) + suffix)
    return tuple(plans)


def evaluate_plan(plan, task_map: Dict[int, Task], elapsed: float,
                  model: DurationModel):
    cumulative_mean = 0.0
    cumulative_variance = 0.0
    total_distance = 0.0
    probabilities = {}
    expected_completion = {}
    expected_lateness = 0.0

    for batch_index, batch in enumerate(plan):
        current = 'bar'
        for task_id in batch:
            mean, std = model.pickup(task_map[task_id])
            cumulative_mean += mean
            cumulative_variance += std ** 2
        for task_id in batch:
            task = task_map[task_id]
            nav_mean, nav_std = model.nav(current, task.location)
            cumulative_mean += nav_mean
            cumulative_variance += nav_std ** 2
            total_distance += distance(current, task.location)
            place_mean, place_std = model.place(task)
            cumulative_mean += place_mean
            cumulative_variance += place_std ** 2
            completion = elapsed + cumulative_mean
            expected_completion[task_id] = completion
            z_value = ((task.deadline - completion)
                       / max(math.sqrt(cumulative_variance), 1e-9))
            probabilities[task_id] = normal_cdf(z_value)
            expected_lateness += max(0.0, completion - task.deadline)
            current = task.location
        if batch_index + 1 < len(plan):
            nav_mean, nav_std = model.nav(current, 'bar')
            cumulative_mean += nav_mean
            cumulative_variance += nav_std ** 2
            total_distance += distance(current, 'bar')

    return {
        'probabilities': probabilities,
        'expected_completion': expected_completion,
        'expected_lateness': expected_lateness,
        'distance': total_distance,
    }


def select_plan(kind: str, available: Sequence[Task], elapsed: float,
                model: DurationModel, capacity: int):
    task_map = {task.task_id: task for task in available}
    task_ids = tuple(sorted(task_map))

    if kind == 'fcfs':
        task = min(available, key=lambda item: (
            item.release, item.deadline, item.task_id))
        plan = ((task.task_id,),)
        evaluation = evaluate_plan(plan, task_map, elapsed, model)
        return plan, evaluation

    if kind == 'edf':
        ordered = sorted(available, key=lambda item: (
            item.deadline, -item.priority, item.release, item.task_id))
        first = tuple(task.task_id for task in ordered[:capacity])
        remainder = tuple((task.task_id,) for task in ordered[capacity:])
        plan = (first,) + remainder
        evaluation = evaluate_plan(plan, task_map, elapsed, model)
        return plan, evaluation

    if kind == 'spatial':
        candidates = []
        size = min(capacity, len(available))
        for selected in itertools.combinations(task_ids, size):
            for ordered in itertools.permutations(selected):
                current = 'bar'
                route_distance = 0.0
                for task_id in ordered:
                    target = task_map[task_id].location
                    route_distance += distance(current, target)
                    current = target
                candidates.append((
                    route_distance,
                    min(task_map[item].deadline for item in ordered),
                    ordered,
                ))
        first = min(candidates)[2]
        remainder = tuple((task_id,) for task_id in task_ids
                          if task_id not in first)
        plan = (first,) + remainder
        evaluation = evaluate_plan(plan, task_map, elapsed, model)
        return plan, evaluation

    best = None
    for plan in enumerate_plans(task_ids, capacity):
        evaluation = evaluate_plan(plan, task_map, elapsed, model)
        probabilities = evaluation['probabilities']
        expected_completion = evaluation['expected_completion']
        if kind == 'deterministic':
            weighted_on_time = sum(
                task.priority
                for task in available
                if expected_completion[task.task_id] <= task.deadline)
            count_on_time = sum(
                expected_completion[task.task_id] <= task.deadline
                for task in available)
            score = (
                weighted_on_time,
                count_on_time,
                -evaluation['expected_lateness'],
                -evaluation['distance'],
            )
        else:
            expected_priority = sum(
                task.priority * probabilities[task.task_id]
                for task in available)
            expected_count = sum(probabilities.values())
            score = (
                expected_priority,
                expected_count,
                -evaluation['expected_lateness'],
                -evaluation['distance'],
            )
        if best is None or score > best[0]:
            best = (score, plan, evaluation)
    return best[1], best[2]


def generate_tasks(regime: Regime, seed: int) -> List[Task]:
    rng = np.random.default_rng(seed)
    count = int(rng.integers(regime.task_min, regime.task_max + 1))
    tables = rng.choice(np.arange(1, 7), size=count, replace=False)
    releases = np.sort(rng.uniform(0.0, regime.release_window, size=count))
    releases[:min(2, count)] = 0.0
    tasks = []
    for task_id in range(count):
        table = int(tables[task_id])
        cup_type = 'hot' if rng.random() < 0.55 else 'ice'
        priority = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
        direct_time = (
            PICKUP_TIME[cup_type]
            + distance('bar', f'table{table}') / NAV_SPEED
            + PLACE_TIME
        )
        slack = direct_time + float(rng.uniform(
            regime.deadline_low, regime.deadline_high))
        tasks.append(Task(
            task_id=task_id,
            table=table,
            cup_type=cup_type,
            release=float(releases[task_id]),
            deadline=float(releases[task_id] + slack),
            priority=priority,
        ))
    return tasks


def simulate_mission(tasks: Sequence[Task], regime: Regime,
                     realization_seed: int, policy_name: str) -> dict:
    config = POLICIES[policy_name]
    model = DurationModel(adaptive=config['adaptive'])
    realization = DurationRealization(
        regime, realization_seed, len(tasks))
    pending = {task.task_id for task in tasks}
    task_map = {task.task_id: task for task in tasks}
    elapsed = 0.0
    location = 'home'
    total_distance = 0.0
    trips = 0
    predictions = {}
    completion_times = {}
    decisions = []

    while pending:
        available = [task_map[task_id] for task_id in pending
                     if task_map[task_id].release <= elapsed + 1e-9]
        if not available:
            elapsed = min(task_map[task_id].release for task_id in pending)
            available = [task_map[task_id] for task_id in pending
                         if task_map[task_id].release <= elapsed + 1e-9]

        if location != 'bar':
            nominal = distance(location, 'bar') / NAV_SPEED
            actual = realization.nav(location, 'bar')
            elapsed += actual
            total_distance += distance(location, 'bar')
            model.observe('nav', nominal, actual)
            location = 'bar'
            newly_available = [task_map[task_id] for task_id in pending
                               if task_map[task_id].release <= elapsed + 1e-9]
            if newly_available:
                available = newly_available

        plan, evaluation = select_plan(
            config['kind'], available, elapsed, model, config['capacity'])
        batch = plan[0]
        trips += 1
        decisions.append({
            'elapsed': elapsed,
            'available': sorted(task.task_id for task in available),
            'selected_batch': list(batch),
            'nav_scale': model.nav_scale,
            'service_scale': model.service_scale,
        })
        for task_id in batch:
            task = task_map[task_id]
            predicted = evaluation['probabilities'][task_id]
            predictions[task_id] = predicted
            nominal = PICKUP_TIME[task.cup_type]
            actual = realization.pickup(task)
            elapsed += actual
            model.observe('service', nominal, actual)

        for task_id in batch:
            task = task_map[task_id]
            nominal = distance(location, task.location) / NAV_SPEED
            actual = realization.nav(location, task.location)
            elapsed += actual
            total_distance += distance(location, task.location)
            model.observe('nav', nominal, actual)
            location = task.location

            nominal = PLACE_TIME
            actual = realization.place(task)
            elapsed += actual
            model.observe('service', nominal, actual)
            completion_times[task_id] = elapsed
            pending.remove(task_id)

    if location != 'home':
        nominal = distance(location, 'home') / NAV_SPEED
        actual = realization.nav(location, 'home')
        elapsed += actual
        total_distance += distance(location, 'home')
        model.observe('nav', nominal, actual)

    on_time = {
        task.task_id: completion_times[task.task_id] <= task.deadline
        for task in tasks
    }
    total_priority = sum(task.priority for task in tasks)
    on_time_priority = sum(
        task.priority for task in tasks if on_time[task.task_id])
    return {
        'task_count': len(tasks),
        'tasks_on_time': int(sum(on_time.values())),
        'task_on_time_rate': float(np.mean(list(on_time.values()))),
        'mission_on_time': bool(all(on_time.values())),
        'on_time_priority_utility': on_time_priority / total_priority,
        'distance': total_distance,
        'elapsed_time': elapsed,
        'trips': trips,
        'predictions': {str(key): value for key, value in predictions.items()},
        'outcomes': {str(key): bool(value) for key, value in on_time.items()},
        'completion_times': {
            str(key): value for key, value in completion_times.items()},
        'decisions': decisions,
        'final_nav_scale': model.nav_scale,
        'final_service_scale': model.service_scale,
    }


def metric_stats(values: Iterable[float]) -> dict:
    array = np.asarray(list(values), dtype=float)
    std = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return {
        'mean': float(np.mean(array)),
        'std': std,
        'ci95': 1.96 * std / math.sqrt(max(len(array), 1)),
    }


def calibration_metrics(probabilities, outcomes, bins: int = 10) -> dict:
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6,
                            1.0 - 1e-6)
    outcomes = np.asarray(outcomes, dtype=float)
    if not len(probabilities):
        return {'count': 0, 'brier': None, 'ece': None, 'nll': None,
                'bins': []}
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    bin_rows = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = ((probabilities >= lower)
                    & (probabilities < upper if upper < 1.0
                       else probabilities <= upper))
        count = int(np.sum(selected))
        if not count:
            continue
        confidence = float(np.mean(probabilities[selected]))
        accuracy = float(np.mean(outcomes[selected]))
        ece += count / len(probabilities) * abs(confidence - accuracy)
        bin_rows.append({
            'lower': float(lower), 'upper': float(upper), 'count': count,
            'confidence': confidence, 'accuracy': accuracy,
        })
    nll = -np.mean(
        outcomes * np.log(probabilities)
        + (1.0 - outcomes) * np.log(1.0 - probabilities))
    return {
        'count': len(probabilities),
        'brier': float(np.mean((probabilities - outcomes) ** 2)),
        'ece': float(ece),
        'nll': float(nll),
        'bins': bin_rows,
    }


def summarize(rows: Sequence[dict]) -> dict:
    probability_values = []
    outcome_values = []
    for row in rows:
        for task_id, probability in row['predictions'].items():
            probability_values.append(probability)
            outcome_values.append(float(row['outcomes'][task_id]))
    return {
        'missions': len(rows),
        'task_on_time_rate': (
            sum(row['tasks_on_time'] for row in rows)
            / sum(row['task_count'] for row in rows)),
        'mission_on_time_rate': float(np.mean([
            row['mission_on_time'] for row in rows])),
        'on_time_priority_utility': metric_stats(
            row['on_time_priority_utility'] for row in rows),
        'distance': metric_stats(row['distance'] for row in rows),
        'elapsed_time': metric_stats(row['elapsed_time'] for row in rows),
        'trips': metric_stats(row['trips'] for row in rows),
        'calibration': calibration_metrics(
            probability_values, outcome_values),
    }


def paired_comparison(proposed: Sequence[dict], baseline: Sequence[dict],
                      metric: str, larger_is_better: bool) -> dict:
    proposed_values = np.asarray([row[metric] for row in proposed], dtype=float)
    baseline_values = np.asarray([row[metric] for row in baseline], dtype=float)
    differences = proposed_values - baseline_values
    if not larger_is_better:
        differences = -differences
    rng = np.random.default_rng(stable_seed(metric, len(differences)))
    bootstrap = np.empty(2000, dtype=float)
    for index in range(len(bootstrap)):
        sample = rng.integers(0, len(differences), len(differences))
        bootstrap[index] = np.mean(differences[sample])
    if np.allclose(differences, 0.0):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(differences, alternative='greater').pvalue)
    return {
        'benefit_mean': float(np.mean(differences)),
        'benefit_ci95': [float(np.quantile(bootstrap, 0.025)),
                         float(np.quantile(bootstrap, 0.975))],
        'wilcoxon_one_sided_p': p_value,
    }


def run_benchmark(missions_per_regime: int, seed: int) -> dict:
    records = {}
    summaries = {}
    comparisons = {}
    for regime in REGIMES:
        regime_records = {policy: [] for policy in POLICIES}
        mission_tasks = []
        for mission_id in range(missions_per_regime):
            task_seed = stable_seed(seed, regime.name, mission_id, 'tasks')
            realization_seed = stable_seed(
                seed, regime.name, mission_id, 'durations')
            tasks = generate_tasks(regime, task_seed)
            mission_tasks.append([asdict(task) for task in tasks])
            for policy in POLICIES:
                row = simulate_mission(
                    tasks, regime, realization_seed, policy)
                row['mission_id'] = mission_id
                regime_records[policy].append(row)
        records[regime.name] = {
            'tasks': mission_tasks,
            'policies': regime_records,
        }
        summaries[regime.name] = {
            policy: summarize(rows)
            for policy, rows in regime_records.items()
        }
        comparisons[regime.name] = {}
        for baseline in POLICIES:
            if baseline == 'prometa':
                continue
            comparisons[regime.name][baseline] = {
                'task_on_time_rate': paired_comparison(
                    regime_records['prometa'], regime_records[baseline],
                    'task_on_time_rate', True),
                'on_time_priority_utility': paired_comparison(
                    regime_records['prometa'], regime_records[baseline],
                    'on_time_priority_utility', True),
                'distance': paired_comparison(
                    regime_records['prometa'], regime_records[baseline],
                    'distance', False),
            }

    pooled = {policy: [] for policy in POLICIES}
    for regime in REGIMES:
        for policy in POLICIES:
            pooled[policy].extend(records[regime.name]['policies'][policy])
    pooled_summary = {policy: summarize(rows)
                      for policy, rows in pooled.items()}
    pooled_comparisons = {}
    for baseline in POLICIES:
        if baseline == 'prometa':
            continue
        pooled_comparisons[baseline] = {
            'task_on_time_rate': paired_comparison(
                pooled['prometa'], pooled[baseline],
                'task_on_time_rate', True),
            'on_time_priority_utility': paired_comparison(
                pooled['prometa'], pooled[baseline],
                'on_time_priority_utility', True),
            'distance': paired_comparison(
                pooled['prometa'], pooled[baseline], 'distance', False),
        }

    return {
        'metadata': {
            'seed': seed,
            'missions_per_regime': missions_per_regime,
            'regimes': [asdict(regime) for regime in REGIMES],
            'policies': POLICIES,
            'evidence_type': 'controlled_event_driven_simulation',
            'paired_realizations': True,
        },
        'summary_by_regime': summaries,
        'pooled_summary': pooled_summary,
        'paired_comparisons_by_regime': comparisons,
        'pooled_paired_comparisons': pooled_comparisons,
        'records': records,
    }


def compact_report(output: dict) -> dict:
    report = {'pooled': {}, 'regimes': {}}
    for policy, row in output['pooled_summary'].items():
        report['pooled'][policy] = {
            'task_on_time_rate': row['task_on_time_rate'],
            'priority_utility': row['on_time_priority_utility']['mean'],
            'distance': row['distance']['mean'],
            'elapsed_time': row['elapsed_time']['mean'],
            'brier': row['calibration']['brier'],
            'ece': row['calibration']['ece'],
        }
    for regime, methods in output['summary_by_regime'].items():
        report['regimes'][regime] = {
            policy: {
                'task_on_time_rate': row['task_on_time_rate'],
                'priority_utility': row['on_time_priority_utility']['mean'],
                'distance': row['distance']['mean'],
            }
            for policy, row in methods.items()
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--missions-per-regime', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20260720)
    parser.add_argument('--output', default=os.path.join(
        ARTIFACT_DIR, 'dynamic_simulation_benchmark.json'))
    args = parser.parse_args()

    output = run_benchmark(args.missions_per_regime, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as handle:
        json.dump(output, handle, indent=2, ensure_ascii=True)
    print(json.dumps(compact_report(output), indent=2))
    print(f'Benchmark written to {args.output}')


if __name__ == '__main__':
    main()
