"""Scalability and robustness benchmark for the ProMeta rolling planner.

Solomon coordinates and time-window widths are mapped into the cafe-service
action model. This is a derived dynamic benchmark, not a solution of the
canonical Solomon fleet-sizing objective.
"""

import argparse
import hashlib
import itertools
import json
import math
import time
import tracemalloc
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_FIT = HERE / "artifacts" / "revision" / "duration_fit.json"
DEFAULT_OUTPUT = HERE / "artifacts" / "revision" / "scalable_benchmark.json"
SOLOMON_DIR = HERE / "benchmarks" / "solomon"
SIZES = (6, 10, 20, 30, 50)


def portable_path(path):
    """Prefer a repository-relative path in generated benchmark metadata."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def stable_seed(*parts):
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def normal_cdf(value):
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def lognormal_factor(rng, mean, cv):
    sigma2 = math.log(1.0 + cv * cv)
    return float(mean * rng.lognormal(-0.5 * sigma2, math.sqrt(sigma2)))


@dataclass(frozen=True)
class Node:
    key: str
    x: float
    y: float
    ready: float = 0.0
    due: float = 1.0


@dataclass(frozen=True)
class MapData:
    name: str
    depot: Node
    customers: tuple
    provenance: str

    def distance(self, source, target):
        return cached_distance(self, source, target)

    def coordinates(self, key):
        if key == "depot":
            return self.depot.x, self.depot.y
        node = next(item for item in self.customers if item.key == key)
        return node.x, node.y


@lru_cache(maxsize=None)
def cached_distance(map_data, source, target):
    sx, sy = map_data.coordinates(source)
    tx, ty = map_data.coordinates(target)
    return math.hypot(sx - tx, sy - ty)


@dataclass(frozen=True)
class Task:
    task_id: int
    node: str
    release: float
    deadline: float
    priority: int


class DurationModel:
    def __init__(self, fit, alpha=0.30, prediction_bias=1.0,
                 planning_cv=None, adaptive=True):
        models = fit["models"]
        self.speed = models["navigation_speed_mps"]
        self.grab = models["grab_seconds"]["mean"]
        self.place = models["place_seconds"]["mean"]
        fitted_cv = np.mean([
            models["navigate_factor"]["cv"],
            models["grab_seconds"]["cv"],
            models["place_seconds"]["cv"],
        ])
        self.cv = float(fitted_cv if planning_cv is None else planning_cv)
        self.alpha = alpha
        self.bias = prediction_bias
        self.adaptive = adaptive
        self.nav_scale = 1.0
        self.service_scale = 1.0

    def moments(self, action, distance=0.0):
        if action == "navigate":
            base = distance / self.speed
            scale = self.nav_scale
        elif action == "grab":
            base = self.grab
            scale = self.service_scale
        else:
            base = self.place
            scale = self.service_scale
        mean = max(base * scale * self.bias, 1e-6)
        return mean, max(mean * self.cv, 0.25)

    def observe(self, action, nominal, actual):
        if not self.adaptive or nominal <= 0:
            return
        ratio = float(np.clip(actual / nominal, 0.35, 3.5))
        if action == "navigate":
            self.nav_scale = ((1.0 - self.alpha) * self.nav_scale
                              + self.alpha * ratio)
        else:
            self.service_scale = ((1.0 - self.alpha) * self.service_scale
                                  + self.alpha * ratio)


class Realization:
    def __init__(self, fit, seed, actual_cv=0.20, nav_shift=1.0,
                 service_shift=1.0):
        self.fit = fit
        self.seed = seed
        self.actual_cv = actual_cv
        self.nav_shift = nav_shift
        self.service_shift = service_shift

    def factor(self, *parts, shift=1.0):
        rng = np.random.default_rng(stable_seed(self.seed, *parts))
        return lognormal_factor(rng, shift, self.actual_cv)

    def navigate(self, map_data, source, target, speed):
        nominal = map_data.distance(source, target) / speed
        return nominal * self.factor("nav", source, target,
                                     shift=self.nav_shift)

    def service(self, action, task_id, nominal):
        return nominal * self.factor(action, task_id,
                                     shift=self.service_shift)


def load_solomon(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 7 or not fields[0].isdigit():
            continue
        idx, x, y, _demand, ready, due, _service = map(float, fields[:7])
        rows.append(Node(str(int(idx)), x, y, ready, due))
    if len(rows) != 101:
        raise ValueError(f"Expected 101 Solomon nodes in {path}, got {len(rows)}")
    depot, customers = rows[0], rows[1:]
    radial = np.median([
        math.hypot(item.x - depot.x, item.y - depot.y)
        for item in customers
    ])
    scale = 4.0 / radial
    normalized = tuple(Node(
        item.key,
        (item.x - depot.x) * scale,
        (item.y - depot.y) * scale,
        item.ready,
        item.due,
    ) for item in customers)
    return MapData(
        Path(path).stem,
        Node("depot", 0.0, 0.0, depot.ready, depot.due),
        normalized,
        "Solomon VRPTW via DIMACS VRPTWController",
    )


def load_maps():
    cafe_points = (
        ("1", 1.35, -5.75), ("2", 1.35, -1.85),
        ("3", 1.35, 1.80), ("4", -2.25, 1.80),
        ("5", -2.25, -1.85), ("6", -2.25, -5.75),
    )
    cafe = MapData(
        "Cafe", Node("depot", 2.55, -3.0),
        tuple(Node(key, x, y) for key, x, y in cafe_points),
        "Rabo cafe geometry",
    )
    return [cafe] + [load_solomon(SOLOMON_DIR / f"{name}.txt")
                     for name in ("C101", "R101", "RC101")]


def generate_tasks(map_data, count, seed, fit, release_factor=1.0,
                   deadline_factor=1.0):
    rng = np.random.default_rng(seed)
    replace = count > len(map_data.customers)
    selected = rng.choice(map_data.customers, size=count, replace=replace)
    release_window = 180.0 * release_factor
    if map_data.name == "Cafe":
        release = np.sort(rng.uniform(0.0, release_window, size=count))
        widths = rng.uniform(180.0, 420.0, size=count)
    else:
        ready = np.asarray([item.ready for item in selected], dtype=float)
        due = np.asarray([item.due for item in selected], dtype=float)
        ready_range = max(float(np.ptp(ready)), 1.0)
        release = (ready - float(np.min(ready))) / ready_range * release_window
        raw_width = np.maximum(due - ready, 1.0)
        widths = raw_width / np.median(raw_width) * 300.0
    release[np.argsort(release)[:min(2, count)]] = 0.0
    speed = fit["models"]["navigation_speed_mps"]
    grab = fit["models"]["grab_seconds"]["mean"]
    place = fit["models"]["place_seconds"]["mean"]
    median_leg = float(np.median([
        map_data.distance("depot", node.key) for node in selected
    ]))
    nominal_horizon = (count / 2.0) * (
        grab + place + 1.35 * median_leg / speed)
    due_order = np.argsort(np.argsort([
        node.due for node in selected
    ])).astype(float)
    if count > 1:
        due_order /= count - 1
    if map_data.name == "Cafe":
        urgency = rng.uniform(0.10, 1.0, size=count)
    else:
        urgency = 0.10 + 0.90 * due_order
    tasks = []
    for task_id, node in enumerate(selected):
        direct = grab + map_data.distance("depot", node.key) / speed + place
        tasks.append(Task(
            task_id, node.key, float(release[task_id]),
            float(release[task_id] + direct
                  + deadline_factor * (
                      0.10 * widths[task_id]
                      + (0.12 + 0.88 * urgency[task_id])
                      * nominal_horizon)),
            int(rng.choice((1, 2, 3), p=(0.45, 0.35, 0.20))),
        ))
    return tasks


def evaluate_normal(plan, tasks, elapsed, model, map_data):
    task_map = {task.task_id: task for task in tasks}
    mean = variance = route_distance = lateness = 0.0
    probabilities = {}
    completion = {}
    for batch_index, batch in enumerate(plan):
        current = "depot"
        for _task_id in batch:
            mu, std = model.moments("grab")
            mean += mu
            variance += std * std
        for task_id in batch:
            task = task_map[task_id]
            leg = map_data.distance(current, task.node)
            mu, std = model.moments("navigate", leg)
            mean += mu
            variance += std * std
            route_distance += leg
            mu, std = model.moments("place")
            mean += mu
            variance += std * std
            completion[task_id] = elapsed + mean
            z = (task.deadline - completion[task_id]) / max(math.sqrt(variance), 1e-9)
            probabilities[task_id] = normal_cdf(z)
            lateness += max(0.0, completion[task_id] - task.deadline)
            current = task.node
        if batch_index + 1 < len(plan):
            leg = map_data.distance(current, "depot")
            mu, std = model.moments("navigate", leg)
            mean += mu
            variance += std * std
            route_distance += leg
    return {"probabilities": probabilities, "completion": completion,
            "lateness": lateness, "distance": route_distance}


def score_evaluation(evaluation, tasks, kind="prometa", robust_z=1.28):
    if kind == "robust":
        on_time = {
            task.task_id: float(evaluation["robust_completion"][task.task_id]
                                <= task.deadline)
            for task in tasks
        }
    else:
        on_time = evaluation["probabilities"]
    return (
        sum(task.priority * on_time[task.task_id] for task in tasks),
        sum(on_time.values()),
        -evaluation["lateness"],
        -evaluation["distance"],
    )


def evaluate_robust(plan, tasks, elapsed, model, map_data, z=1.28):
    result = evaluate_normal(plan, tasks, elapsed, model, map_data)
    task_map = {task.task_id: task for task in tasks}
    robust_time = elapsed
    robust_completion = {}
    for batch_index, batch in enumerate(plan):
        current = "depot"
        for _ in batch:
            mu, std = model.moments("grab")
            robust_time += mu + z * std
        for task_id in batch:
            leg = map_data.distance(current, task_map[task_id].node)
            mu, std = model.moments("navigate", leg)
            robust_time += mu + z * std
            mu, std = model.moments("place")
            robust_time += mu + z * std
            robust_completion[task_id] = robust_time
            current = task_map[task_id].node
        if batch_index + 1 < len(plan):
            leg = map_data.distance(current, "depot")
            mu, std = model.moments("navigate", leg)
            robust_time += mu + z * std
    result["robust_completion"] = robust_completion
    return result


def evaluate_saa(plan, tasks, elapsed, model, map_data, seed, scenarios=24):
    base = evaluate_normal(plan, tasks, elapsed, model, map_data)
    task_map = {task.task_id: task for task in tasks}
    counts = {task.task_id: 0.0 for task in tasks}
    lateness = 0.0
    rng = np.random.default_rng(seed)
    for _ in range(scenarios):
        now = elapsed
        for batch_index, batch in enumerate(plan):
            current = "depot"
            for _task_id in batch:
                mu, _std = model.moments("grab")
                now += mu * lognormal_factor(rng, 1.0, model.cv)
            for task_id in batch:
                leg = map_data.distance(current, task_map[task_id].node)
                mu, _std = model.moments("navigate", leg)
                now += mu * lognormal_factor(rng, 1.0, model.cv)
                mu, _std = model.moments("place")
                now += mu * lognormal_factor(rng, 1.0, model.cv)
                counts[task_id] += float(now <= task_map[task_id].deadline)
                lateness += max(0.0, now - task_map[task_id].deadline)
                current = task_map[task_id].node
            if batch_index + 1 < len(plan):
                leg = map_data.distance(current, "depot")
                mu, _std = model.moments("navigate", leg)
                now += mu * lognormal_factor(rng, 1.0, model.cv)
    base["probabilities"] = {key: value / scenarios
                             for key, value in counts.items()}
    base["lateness"] = lateness / scenarios
    return base


def urgent_shortlist(tasks, elapsed, model, map_data, limit):
    def key(task):
        direct = (model.moments("grab")[0]
                  + model.moments("navigate", map_data.distance(
                      "depot", task.node))[0]
                  + model.moments("place")[0])
        return (task.deadline - elapsed - direct - 20.0 * task.priority,
                task.deadline, task.task_id)
    return sorted(tasks, key=key)[:limit]


def candidate_batches(tasks, elapsed, model, map_data, capacity, limit):
    short = urgent_shortlist(tasks, elapsed, model, map_data,
                             min(limit, len(tasks)))
    ids = [task.task_id for task in short]
    batches = []
    for size in range(1, min(capacity, len(ids)) + 1):
        for chosen in itertools.combinations(ids, size):
            batches.extend(itertools.permutations(chosen))
    return batches


def greedy_rollout(first, tasks, elapsed, model, map_data, capacity):
    remaining = {task.task_id: task for task in tasks
                 if task.task_id not in first}
    plan = [tuple(first)]
    while remaining:
        urgent = urgent_shortlist(
            list(remaining.values()), elapsed, model, map_data,
            min(capacity, len(remaining)))
        batch = []
        current = "depot"
        candidates = {task.task_id: task for task in urgent}
        while candidates:
            next_id = min(
                candidates,
                key=lambda item: (
                    map_data.distance(current, candidates[item].node),
                    candidates[item].deadline,
                    item,
                ),
            )
            batch.append(next_id)
            current = candidates.pop(next_id).node
        plan.append(tuple(batch))
        for task_id in batch:
            remaining.pop(task_id)
    return tuple(plan)


@lru_cache(maxsize=None)
def exact_plans(task_ids, capacity):
    if not task_ids:
        return ((),)
    plans = []
    for size in range(1, min(capacity, len(task_ids)) + 1):
        for chosen in itertools.combinations(task_ids, size):
            remaining = tuple(item for item in task_ids if item not in chosen)
            for batch in itertools.permutations(chosen):
                for suffix in exact_plans(remaining, capacity):
                    plans.append((batch,) + suffix)
    return tuple(plans)


def beam_plans(tasks, elapsed, model, map_data, capacity, width=128):
    """Retain high-upper-bound partial plans for small released queues."""
    task_map = {task.task_id: task for task in tasks}
    states = [((), tuple(sorted(task_map)))]
    while any(remaining for _plan, remaining in states):
        expanded = []
        for plan, remaining in states:
            if not remaining:
                expanded.append((plan, remaining))
                continue
            for size in range(1, min(capacity, len(remaining)) + 1):
                for chosen in itertools.combinations(remaining, size):
                    rest = tuple(item for item in remaining
                                 if item not in chosen)
                    for batch in itertools.permutations(chosen):
                        candidate = plan + (batch,)
                        served_ids = [item for group in candidate
                                      for item in group]
                        served = [task_map[item] for item in served_ids]
                        evaluation = evaluate_normal(
                            candidate, served, elapsed, model, map_data)
                        partial = score_evaluation(evaluation, served)
                        optimistic = (
                            partial[0] + sum(task_map[item].priority
                                             for item in rest),
                            partial[1] + len(rest),
                            partial[2], partial[3],
                        )
                        expanded.append((candidate, rest, optimistic))
        normalized = []
        for row in expanded:
            if len(row) == 2:
                normalized.append((row[0], row[1], (math.inf,) * 4))
            else:
                normalized.append(row)
        normalized.sort(key=lambda row: row[2], reverse=True)
        states = [(plan, remaining)
                  for plan, remaining, _score in normalized[:width]]
    return [plan for plan, _remaining in states]


def select_plan(kind, tasks, elapsed, model, map_data, capacity=2,
                decision_seed=0, exact=False):
    if kind == "edf":
        ordered = sorted(tasks, key=lambda item: (
            item.deadline, -item.priority, item.task_id))
        first = tuple(item.task_id for item in ordered[:capacity])
        return greedy_rollout(first, tasks, elapsed, model, map_data, capacity), None
    if kind == "spatial":
        candidates = candidate_batches(
            tasks, elapsed, model, map_data, capacity, 8)
        first = min(candidates, key=lambda batch: sum(
            map_data.distance("depot" if index == 0 else
                              next(task.node for task in tasks
                                   if task.task_id == batch[index - 1]),
                              next(task.node for task in tasks
                                   if task.task_id == task_id))
            for index, task_id in enumerate(batch)))
        return greedy_rollout(first, tasks, elapsed, model, map_data, capacity), None

    if exact:
        plans = exact_plans(tuple(sorted(task.task_id for task in tasks)), capacity)
    elif kind == "prometa" and len(tasks) <= 6:
        plans = beam_plans(tasks, elapsed, model, map_data, capacity)
    else:
        limit = 5 if kind == "saa" else (6 if capacity > 2 else 8)
        batches = candidate_batches(
            tasks, elapsed, model, map_data, capacity, limit)
        plans = [greedy_rollout(batch, tasks, elapsed, model,
                                map_data, capacity) for batch in batches]

    best = None
    for index, plan in enumerate(plans):
        if kind == "robust":
            evaluation = evaluate_robust(plan, tasks, elapsed, model, map_data)
        elif kind == "saa":
            evaluation = evaluate_saa(
                plan, tasks, elapsed, model, map_data,
                stable_seed(decision_seed, "common_scenarios"))
        else:
            evaluation = evaluate_normal(plan, tasks, elapsed, model, map_data)
        score = score_evaluation(evaluation, tasks, kind)
        if best is None or score > best[0]:
            best = (score, plan, evaluation)
    return best[1], best[2]


def simulate(tasks, map_data, fit, policy, seed, alpha=0.30,
             planning_cv=None, capacity=2, deadline_factor=1.0,
             prediction_bias=1.0, actual_cv=0.20):
    model = DurationModel(fit, alpha, prediction_bias, planning_cv,
                          adaptive=True)
    realization = Realization(
        fit, seed, actual_cv=actual_cv, nav_shift=1.20,
        service_shift=1.15)
    task_map = {task.task_id: task for task in tasks}
    pending = set(task_map)
    now = 0.0
    location = "depot"
    distance_total = 0.0
    completion = {}
    plan_times = []
    peak_bytes = 0
    predictions = {}
    while pending:
        available = [task_map[item] for item in pending
                     if task_map[item].release <= now + 1e-9]
        if not available:
            now = min(task_map[item].release for item in pending)
            available = [task_map[item] for item in pending
                         if task_map[item].release <= now + 1e-9]
        if location != "depot":
            leg = map_data.distance(location, "depot")
            nominal = leg / model.speed
            actual = realization.navigate(
                map_data, location, "depot", model.speed)
            now += actual
            distance_total += leg
            model.observe("navigate", nominal, actual)
            location = "depot"
            available = [task_map[item] for item in pending
                         if task_map[item].release <= now + 1e-9]

        started = time.perf_counter()
        plan, evaluation = select_plan(
            policy, available, now, model, map_data, capacity,
            stable_seed(seed, len(pending), policy))
        plan_times.append(time.perf_counter() - started)
        batch = plan[0]
        if evaluation is None:
            evaluation = evaluate_normal(plan, available, now, model, map_data)
        for task_id in batch:
            predictions[task_id] = evaluation["probabilities"].get(task_id, 0.0)
            nominal = model.grab
            actual = realization.service("grab", task_id, nominal)
            now += actual
            model.observe("grab", nominal, actual)
        for task_id in batch:
            task = task_map[task_id]
            leg = map_data.distance(location, task.node)
            nominal = leg / model.speed
            actual = realization.navigate(
                map_data, location, task.node, model.speed)
            now += actual
            distance_total += leg
            model.observe("navigate", nominal, actual)
            nominal = model.place
            actual = realization.service("place", task_id, nominal)
            now += actual
            model.observe("place", nominal, actual)
            location = task.node
            completion[task_id] = now
            pending.remove(task_id)

    on_time = np.asarray([
        completion[task.task_id] <= task.deadline for task in tasks
    ], dtype=float)
    priorities = np.asarray([task.priority for task in tasks], dtype=float)
    brier = np.mean([
        (predictions.get(task.task_id, 0.0) - on_time[index]) ** 2
        for index, task in enumerate(tasks)
    ])
    return {
        "on_time": float(np.mean(on_time)),
        "priority_utility": float(np.sum(priorities * on_time)
                                  / np.sum(priorities)),
        "distance": distance_total,
        "elapsed": now,
        "planning_ms_mean": 1000.0 * float(np.mean(plan_times)),
        "planning_ms_p95": 1000.0 * float(np.percentile(plan_times, 95)),
        "peak_memory_kib": peak_bytes / 1024.0,
        "brier": float(brier),
    }


def summarize(rows, keys):
    groups = {}
    for row in rows:
        group_key = tuple(row[key] for key in keys)
        groups.setdefault(group_key, []).append(row)
    output = []
    metrics = ("on_time", "priority_utility", "distance", "elapsed",
               "planning_ms_mean", "planning_ms_p95", "peak_memory_kib",
               "brier")
    for group_key, members in groups.items():
        result = dict(zip(keys, group_key))
        result["count"] = len(members)
        for metric in metrics:
            values = [member[metric] for member in members if metric in member]
            if values:
                result[metric] = float(np.mean(values))
        output.append(result)
    return output


def run_scalability(maps, fit, repeats):
    rows = []
    warm_tasks = generate_tasks(
        maps[0], SIZES[0], stable_seed("scale", "warmup"), fit)
    for policy in ("prometa", "robust", "saa"):
        select_plan(
            policy, warm_tasks, 0.0, DurationModel(fit), maps[0],
            decision_seed=stable_seed("scale", "warmup", policy))
    for map_data in maps:
        for size in SIZES:
            for repeat in range(repeats):
                tasks = generate_tasks(
                    map_data, size, stable_seed("scale", map_data.name,
                                                size, repeat), fit)
                for policy in ("prometa", "robust", "saa"):
                    model = DurationModel(fit)
                    tracemalloc.start()
                    started = time.perf_counter()
                    select_plan(policy, tasks, 0.0, model, map_data,
                                decision_seed=stable_seed(
                                    "scale", policy, repeat))
                    runtime = time.perf_counter() - started
                    _current, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rows.append({
                        "map": map_data.name, "size": size,
                        "repeat": repeat, "policy": policy,
                        "planning_ms_mean": runtime * 1000.0,
                        "planning_ms_p95": runtime * 1000.0,
                        "peak_memory_kib": peak / 1024.0,
                    })
    return rows


def run_exact_quality(maps, fit, repeats):
    rows = []
    for map_data in maps:
        for repeat in range(repeats):
            tasks = generate_tasks(
                map_data, 6, stable_seed("exact", map_data.name, repeat), fit,
                release_factor=0.0)
            tasks = [Task(t.task_id, t.node, 0.0, t.deadline, t.priority)
                     for t in tasks]
            model = DurationModel(fit)
            started = time.perf_counter()
            exact_plan, exact_eval = select_plan(
                "prometa", tasks, 0.0, model, map_data, exact=True)
            exact_time = time.perf_counter() - started
            started = time.perf_counter()
            approx_plan, approx_eval = select_plan(
                "prometa", tasks, 0.0, model, map_data)
            approx_time = time.perf_counter() - started
            exact_score = score_evaluation(exact_eval, tasks)[0]
            approx_score = score_evaluation(approx_eval, tasks)[0]
            rows.append({
                "map": map_data.name, "repeat": repeat,
                "exact_priority_score": exact_score,
                "approx_priority_score": approx_score,
                "priority_gap_pct": 100.0 * max(0.0, exact_score - approx_score)
                / max(abs(exact_score), 1e-9),
                "distance_gap_pct": 100.0 * (
                    approx_eval["distance"] - exact_eval["distance"])
                / max(exact_eval["distance"], 1e-9),
                "exact_runtime_ms": exact_time * 1000.0,
                "approx_runtime_ms": approx_time * 1000.0,
                "exact_plan": exact_plan,
                "approx_plan": approx_plan,
            })
    return rows


def run_map_comparison(maps, fit, missions, size=20):
    rows = []
    for map_data in maps:
        for mission in range(missions):
            seed = stable_seed("maps", map_data.name, mission)
            tasks = generate_tasks(map_data, size, seed, fit)
            for policy in ("spatial", "edf", "robust", "saa", "prometa"):
                result = simulate(tasks, map_data, fit, policy,
                                  stable_seed(seed, "duration"))
                result.update({"map": map_data.name, "mission": mission,
                               "policy": policy, "size": size})
                rows.append(result)
    return rows


def sensitivity_settings():
    settings = [{"factor": "reference", "value": 1.0}]
    for value in (0.10, 0.50, 0.70):
        settings.append({"factor": "alpha", "value": value})
    for value in (0.10, 0.30, 0.45):
        settings.append({"factor": "cv", "value": value})
    for value in (1, 3):
        settings.append({"factor": "capacity", "value": value})
    for value in (0.75, 1.25):
        settings.append({"factor": "deadline", "value": value})
    for value in (0.50, 1.50):
        settings.append({"factor": "release", "value": value})
    for value in (0.80, 1.20):
        settings.append({"factor": "bias", "value": value})
    return settings


def run_sensitivity(map_data, fit, missions, size=20):
    rows = []
    for setting in sensitivity_settings():
        for mission in range(missions):
            factor, value = setting["factor"], setting["value"]
            release_factor = value if factor == "release" else 1.0
            deadline_factor = value if factor == "deadline" else 1.0
            seed = stable_seed("sensitivity", mission)
            tasks = generate_tasks(
                map_data, size, seed, fit, release_factor, deadline_factor)
            result = simulate(
                tasks, map_data, fit, "prometa", stable_seed(seed, "duration"),
                alpha=value if factor == "alpha" else 0.30,
                planning_cv=value if factor == "cv" else None,
                capacity=int(value) if factor == "capacity" else 2,
                prediction_bias=value if factor == "bias" else 1.0,
                actual_cv=value if factor == "cv" else 0.20,
            )
            result.update({"factor": factor, "value": value,
                           "mission": mission, "size": size,
                           "map": map_data.name})
            rows.append(result)
    return rows


def run(args):
    fit = json.loads(Path(args.duration_fit).read_text(encoding="utf-8"))
    maps = load_maps()
    scalability = run_scalability(maps, fit, args.scale_repeats)
    exact = run_exact_quality(maps, fit, args.exact_repeats)
    map_rows = run_map_comparison(maps, fit, args.map_missions)
    sensitivity = run_sensitivity(
        next(item for item in maps if item.name == "RC101"), fit,
        args.sensitivity_missions)
    result = {
        "metadata": {
            "evidence_type": "controlled_event_driven_simulation",
            "sizes": SIZES,
            "maps": [{"name": item.name,
                      "provenance": item.provenance} for item in maps],
            "duration_fit": portable_path(args.duration_fit),
            "scale_repeats": args.scale_repeats,
            "exact_repeats": args.exact_repeats,
            "map_missions": args.map_missions,
            "sensitivity_missions": args.sensitivity_missions,
            "solomon_note": (
                "Coordinates and time-window widths are mapped into the "
                "cafe-service model; canonical VRPTW BKS values are not used."),
        },
        "scalability": scalability,
        "scalability_summary": summarize(
            scalability, ("map", "size", "policy")),
        "exact_quality": exact,
        "exact_quality_summary": summarize_exact(exact),
        "map_comparison": map_rows,
        "map_summary": summarize(map_rows, ("map", "policy")),
        "sensitivity": sensitivity,
        "sensitivity_summary": summarize(
            sensitivity, ("factor", "value")),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summarize_exact(rows):
    output = []
    for map_name in sorted({row["map"] for row in rows}):
        members = [row for row in rows if row["map"] == map_name]
        result = {"map": map_name, "count": len(members)}
        for key in ("priority_gap_pct", "distance_gap_pct",
                    "exact_runtime_ms", "approx_runtime_ms"):
            values = np.asarray([row[key] for row in members], dtype=float)
            result[key] = float(np.mean(values))
            result[f"{key}_p95"] = float(np.percentile(values, 95))
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scale-repeats", type=int, default=10)
    parser.add_argument("--exact-repeats", type=int, default=20)
    parser.add_argument("--map-missions", type=int, default=40)
    parser.add_argument("--sensitivity-missions", type=int, default=30)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({
        "scalability_rows": len(result["scalability"]),
        "exact_rows": len(result["exact_quality"]),
        "map_rows": len(result["map_comparison"]),
        "sensitivity_rows": len(result["sensitivity"]),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
