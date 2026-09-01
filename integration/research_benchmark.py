"""Reproducible scheduling benchmark for the ProMeta paper revision.

This benchmark keeps simulated scheduling evidence separate from robot logs.
It evaluates fixed policies and multi-seed Double DQN models on the same held-
out task instances and writes all per-instance measurements to JSON.
"""

import argparse
import heapq
import json
import math
import os
from typing import Callable, Dict, List

import numpy as np

from dynamic_simulation_benchmark import enumerate_plans
from rl_agent import (CafeRLEnv, DQNAgent, DeliveryTask, clone_tasks,
                      set_global_seed, train)


DEFAULT_SEEDS = [11, 23, 37, 53, 71]
ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'artifacts', 'revision')


def pickup_action(table_num: int) -> int:
    return CafeRLEnv.NUM_LOCATIONS + table_num - 1


def table_action(table_num: int) -> int:
    return CafeRLEnv.LOCATION_NAMES.index(f'table{table_num}')


def sequential_policy(env: CafeRLEnv) -> int:
    if env.current_loc == 'bar':
        if env.carried_cups:
            return table_action(env.carried_cups[0][2])
        task = min(env._unfetched_tasks(), key=lambda item: item.task_id)
        return pickup_action(task.target_table)
    if env.carried_cups:
        return table_action(env.carried_cups[0][2])
    if env._unfetched_tasks():
        return CafeRLEnv.LOCATION_NAMES.index('bar')
    return CafeRLEnv.LOCATION_NAMES.index('home')


def spatial_policy(env: CafeRLEnv) -> int:
    if env.current_loc == 'bar':
        pending = env._unfetched_tasks()
        if pending and len(env.carried_cups) < env.MAX_CARRIED:
            reference = ('bar' if not env.carried_cups
                         else f'table{env.carried_cups[0][2]}')
            task = min(
                pending,
                key=lambda item: (
                    env._get_distance(reference, item.target_name),
                    item.task_id),
            )
            return pickup_action(task.target_table)
        if env.carried_cups:
            task = min(
                env.carried_cups,
                key=lambda cup: env._get_distance(
                    env.current_loc, f'table{cup[2]}'))
            return table_action(task[2])
    if env.carried_cups:
        task = min(
            env.carried_cups,
            key=lambda cup: env._get_distance(
                env.current_loc, f'table{cup[2]}'))
        return table_action(task[2])
    if env._unfetched_tasks():
        return CafeRLEnv.LOCATION_NAMES.index('bar')
    return CafeRLEnv.LOCATION_NAMES.index('home')


def edf_policy(env: CafeRLEnv) -> int:
    def priority(task: DeliveryTask):
        return (task.deadline <= 0,
                task.deadline if task.deadline > 0 else float('inf'),
                env._get_distance(env.current_loc, task.target_name),
                task.task_id)

    if env.current_loc == 'bar':
        pending = env._unfetched_tasks()
        if pending and len(env.carried_cups) < env.MAX_CARRIED:
            return pickup_action(min(pending, key=priority).target_table)
        if env.carried_cups:
            carried_tasks = [
                next(task for task in env.tasks if task.task_id == cup[0])
                for cup in env.carried_cups
            ]
            return table_action(min(carried_tasks, key=priority).target_table)
    if env.carried_cups:
        carried_tasks = [
            next(task for task in env.tasks if task.task_id == cup[0])
            for cup in env.carried_cups
        ]
        return table_action(min(carried_tasks, key=priority).target_table)
    if env._unfetched_tasks():
        return CafeRLEnv.LOCATION_NAMES.index('bar')
    return CafeRLEnv.LOCATION_NAMES.index('home')


def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def evaluate_static_prometa_plan(plan, tasks: List[DeliveryTask],
                                 coefficient_of_variation: float = 0.18):
    """Score a capacity-two plan under the diagnostic's fixed-time model."""
    env = CafeRLEnv()
    elapsed = env._get_distance('home', 'bar') / env.NAV_SPEED
    variance = (elapsed * coefficient_of_variation) ** 2
    route_distance = env._get_distance('home', 'bar')
    probabilities = {}
    expected_lateness = 0.0

    for batch_index, batch in enumerate(plan):
        current = 'bar'
        for _task_id in batch:
            elapsed += env.GRAB_TIME
            variance += (env.GRAB_TIME * coefficient_of_variation) ** 2
        for task_id in batch:
            task = tasks[task_id]
            navigation = (env._get_distance(current, task.target_name)
                          / env.NAV_SPEED)
            elapsed += navigation
            variance += (navigation * coefficient_of_variation) ** 2
            route_distance += env._get_distance(current, task.target_name)
            elapsed += env.PLACE_TIME
            variance += (env.PLACE_TIME * coefficient_of_variation) ** 2
            if task.deadline > 0:
                z_value = ((task.deadline - elapsed)
                           / max(math.sqrt(variance), 1e-9))
                probabilities[task_id] = normal_cdf(z_value)
                expected_lateness += max(0.0, elapsed - task.deadline)
            current = task.target_name
        if batch_index + 1 < len(plan):
            navigation = env._get_distance(current, 'bar') / env.NAV_SPEED
            elapsed += navigation
            variance += (navigation * coefficient_of_variation) ** 2
            route_distance += env._get_distance(current, 'bar')

    return (
        sum(probabilities.values()),
        -expected_lateness,
        -route_distance,
    )


def run_static_prometa(tasks: List[DeliveryTask]) -> dict:
    """Evaluate exact small-instance ProMeta on the learning test set."""
    task_ids = tuple(range(len(tasks)))
    plan = max(
        enumerate_plans(task_ids, CafeRLEnv.MAX_CARRIED),
        key=lambda candidate: evaluate_static_prometa_plan(candidate, tasks),
    )

    env = CafeRLEnv(max_steps=40)
    env.reset(tasks=clone_tasks(tasks))
    total_reward = 0.0
    actions = []

    def execute(action):
        nonlocal total_reward
        _state, reward, _done, info = env.step(action)
        total_reward += reward
        actions.append(env.ACTION_NAMES[action])
        return info

    info = execute(env.LOCATION_NAMES.index('bar'))
    for batch_index, batch in enumerate(plan):
        for task_id in batch:
            table_num = tasks[task_id].target_table
            info = execute(pickup_action(table_num))
        for task_id in batch:
            table_num = tasks[task_id].target_table
            info = execute(table_action(table_num))
        if batch_index + 1 < len(plan):
            info = execute(env.LOCATION_NAMES.index('bar'))
    info = execute(env.LOCATION_NAMES.index('home'))

    deadline_tasks = [task for task in env.tasks if task.deadline > 0]
    deadlines_met = sum(
        env.task_completion_times.get(task.task_id, float('inf'))
        <= task.deadline for task in deadline_tasks)
    return {
        'reward': total_reward,
        'distance': info['total_distance'],
        'elapsed_time': info['elapsed_time'],
        'trips': info['trip_count'],
        'steps': env.step_count,
        'completed': info['completed'],
        'task_count': info['total_tasks'],
        'deadlines_met': deadlines_met,
        'deadline_count': len(deadline_tasks),
        'actions': actions,
    }


def run_policy(tasks: List[DeliveryTask],
               policy: Callable[[CafeRLEnv], int]) -> dict:
    env = CafeRLEnv(max_steps=40)
    state = env.reset(tasks=clone_tasks(tasks))
    done = False
    total_reward = 0.0
    actions = []
    while not done:
        action = policy(env)
        if not env.get_action_mask()[action]:
            raise RuntimeError(
                f'Policy selected illegal action {env.ACTION_NAMES[action]}')
        state, reward, done, info = env.step(action)
        total_reward += reward
        actions.append(env.ACTION_NAMES[action])
    deadline_tasks = [task for task in env.tasks if task.deadline > 0]
    deadlines_met = sum(
        env.task_completion_times.get(task.task_id, float('inf'))
        <= task.deadline for task in deadline_tasks)
    return {
        'reward': total_reward,
        'distance': info['total_distance'],
        'elapsed_time': info['elapsed_time'],
        'trips': info['trip_count'],
        'steps': env.step_count,
        'completed': info['completed'],
        'task_count': info['total_tasks'],
        'deadlines_met': deadlines_met,
        'deadline_count': len(deadline_tasks),
        'actions': actions,
    }


def run_agent(tasks: List[DeliveryTask], agent: DQNAgent) -> dict:
    env = CafeRLEnv(max_steps=40)
    state = env.reset(tasks=clone_tasks(tasks))
    done = False
    total_reward = 0.0
    actions = []
    while not done:
        mask = env.get_action_mask()
        action = agent.select_action(state, mask, training=False)
        state, reward, done, info = env.step(action)
        total_reward += reward
        actions.append(env.ACTION_NAMES[action])
    deadline_tasks = [task for task in env.tasks if task.deadline > 0]
    deadlines_met = sum(
        env.task_completion_times.get(task.task_id, float('inf'))
        <= task.deadline for task in deadline_tasks)
    return {
        'reward': total_reward,
        'distance': info['total_distance'],
        'elapsed_time': info['elapsed_time'],
        'trips': info['trip_count'],
        'steps': env.step_count,
        'completed': info['completed'],
        'task_count': info['total_tasks'],
        'deadlines_met': deadlines_met,
        'deadline_count': len(deadline_tasks),
        'actions': actions,
    }


def distance_oracle(tasks: List[DeliveryTask]) -> float:
    """Exact minimum travel distance under the two-cup capacity constraint."""
    env = CafeRLEnv()
    task_count = len(tasks)
    start = ('home', (1 << task_count) - 1, 0)
    frontier = [(0.0, start)]
    best = {start: 0.0}

    while frontier:
        cost, state = heapq.heappop(frontier)
        if cost > best[state] + 1e-12:
            continue
        loc, pending, carried = state
        if pending == 0 and carried == 0:
            return cost + env._get_distance(loc, 'home')

        transitions = []
        if loc == 'bar':
            if carried.bit_count() < env.MAX_CARRIED:
                for idx in range(task_count):
                    bit = 1 << idx
                    if pending & bit:
                        transitions.append((
                            0.0, ('bar', pending ^ bit, carried | bit)))
            for idx, task in enumerate(tasks):
                bit = 1 << idx
                if carried & bit:
                    target = task.target_name
                    transitions.append((
                        env._get_distance(loc, target),
                        (target, pending, carried ^ bit)))
        elif carried:
            for idx, task in enumerate(tasks):
                bit = 1 << idx
                if carried & bit:
                    target = task.target_name
                    transitions.append((
                        env._get_distance(loc, target),
                        (target, pending, carried ^ bit)))
        elif pending:
            transitions.append((env._get_distance(loc, 'bar'),
                                ('bar', pending, carried)))

        for extra, next_state in transitions:
            next_cost = cost + extra
            if next_cost + 1e-12 < best.get(next_state, float('inf')):
                best[next_state] = next_cost
                heapq.heappush(frontier, (next_cost, next_state))
    raise RuntimeError('Distance oracle failed to find a feasible route')


def generate_test_scenarios(count: int, seed: int = 20260719):
    rng = np.random.default_rng(seed)
    env = CafeRLEnv()
    scenarios = []
    for scenario_id in range(count):
        task_count = int(rng.integers(2, 7))
        tables = rng.choice(np.arange(1, 7), size=task_count,
                            replace=False)
        tasks = []
        for task_id, table_num in enumerate(tables.tolist()):
            cup_type = 'hot' if rng.random() < 0.5 else 'ice'
            deadline = 0.0
            if rng.random() < 0.7:
                direct_time = (
                    env._get_distance('home', 'bar') / env.NAV_SPEED
                    + env.GRAB_TIME
                    + env._get_distance('bar', f'table{table_num}')
                    / env.NAV_SPEED
                    + env.PLACE_TIME
                )
                deadline = float(direct_time * rng.uniform(1.0, 2.2))
            tasks.append(DeliveryTask(
                task_id=task_id,
                cup_type=cup_type,
                target_table=int(table_num),
                deadline=deadline,
            ))
        scenarios.append({
            'scenario_id': scenario_id,
            'tasks': tasks,
            'oracle_distance': distance_oracle(tasks),
        })
    return scenarios


def summarize(rows: List[dict]) -> dict:
    def stats(key: str):
        values = np.asarray([row[key] for row in rows], dtype=float)
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        return {
            'mean': float(np.mean(values)),
            'std': std,
            'ci95': 1.96 * std / math.sqrt(max(len(values), 1)),
        }

    deadline_count = sum(row['deadline_count'] for row in rows)
    return {
        'n': len(rows),
        'completion_rate': float(np.mean([
            row['completed'] / row['task_count'] for row in rows])),
        'deadline_satisfaction': (
            sum(row['deadlines_met'] for row in rows) / deadline_count
            if deadline_count else None),
        'distance': stats('distance'),
        'elapsed_time': stats('elapsed_time'),
        'trips': stats('trips'),
        'steps': stats('steps'),
    }


def bootstrap_deadline_difference(proposed: List[dict], baseline: List[dict],
                                  seed: int = 20260827,
                                  resamples: int = 5000) -> dict:
    """Paired mission bootstrap for aggregate deadline-satisfaction change."""
    rng = np.random.default_rng(seed)
    proposed_met = np.asarray(
        [row['deadlines_met'] for row in proposed], dtype=float)
    baseline_met = np.asarray(
        [row['deadlines_met'] for row in baseline], dtype=float)
    counts = np.asarray(
        [row['deadline_count'] for row in proposed], dtype=float)
    differences = []
    for _ in range(resamples):
        indices = rng.integers(0, len(proposed), size=len(proposed))
        denominator = counts[indices].sum()
        differences.append(
            (proposed_met[indices].sum() - baseline_met[indices].sum())
            / denominator if denominator else 0.0)
    observed = ((proposed_met.sum() - baseline_met.sum()) / counts.sum())
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {
        'difference': float(observed),
        'ci95': [float(lower), float(upper)],
        'unit': 'proportion',
        'resamples': resamples,
    }


def train_models(seeds: List[int], episodes: int) -> List[str]:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    paths = []
    for seed in seeds:
        set_global_seed(seed)
        env = CafeRLEnv(max_steps=40)
        agent = DQNAgent(
            state_dim=env.state_dim,
            action_dim=env.action_dim,
            hidden_dim=256,
            lr=1e-4,
            gamma=0.99,
        )
        model_path = os.path.join(
            ARTIFACT_DIR, f'cafe_dqn_seed{seed}.pth')
        train(
            env,
            agent,
            episodes=episodes,
            max_tasks_per_episode=6,
            save_path=model_path,
            save_every=episodes + 1,
            log_every=max(episodes // 5, 1),
            eval_every=max(episodes // 5, 100),
            seed=seed,
        )
        paths.append(model_path)
    return paths


def load_agents(paths: List[str]) -> List[DQNAgent]:
    agents = []
    for path in paths:
        env = CafeRLEnv(max_steps=40)
        agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim)
        if not agent.load_model(path):
            raise RuntimeError(f'Unable to load benchmark model: {path}')
        agent.epsilon = 0.0
        agents.append(agent)
    return agents


def serialize_tasks(tasks: List[DeliveryTask]) -> List[dict]:
    return [{
        'task_id': task.task_id,
        'cup_type': task.cup_type,
        'target_table': task.target_table,
        'deadline': task.deadline,
    } for task in tasks]


def run_benchmark(agents: List[DQNAgent], scenario_count: int,
                  test_seed: int) -> dict:
    scenarios = generate_test_scenarios(scenario_count, test_seed)
    policy_functions: Dict[str, Callable] = {
        'sequential': sequential_policy,
        'spatial_greedy': spatial_policy,
        'edf': edf_policy,
    }
    per_method = {name: [] for name in policy_functions}
    per_method['double_dqn'] = []
    per_method['prometa_exact'] = []
    records = []

    for scenario in scenarios:
        scenario_record = {
            'scenario_id': scenario['scenario_id'],
            'tasks': serialize_tasks(scenario['tasks']),
            'oracle_distance': scenario['oracle_distance'],
            'methods': {},
        }
        for name, policy in policy_functions.items():
            result = run_policy(scenario['tasks'], policy)
            per_method[name].append(result)
            scenario_record['methods'][name] = result

        prometa_result = run_static_prometa(scenario['tasks'])
        per_method['prometa_exact'].append(prometa_result)
        scenario_record['methods']['prometa_exact'] = prometa_result

        seed_results = [run_agent(scenario['tasks'], agent)
                        for agent in agents]

        def average_seed_results(items):
            averaged = {}
            for key in ('reward', 'distance', 'elapsed_time', 'trips', 'steps',
                        'completed', 'task_count', 'deadlines_met',
                        'deadline_count'):
                averaged[key] = float(np.mean([
                    result[key] for result in items]))
            averaged['actions'] = items[0]['actions']
            return averaged

        averaged = average_seed_results(seed_results)
        per_method['double_dqn'].append(averaged)
        scenario_record['methods']['double_dqn'] = {
            'mean_over_seeds': averaged,
            'per_seed': seed_results,
        }
        records.append(scenario_record)

    summaries = {
        name: summarize(rows) for name, rows in per_method.items()
    }
    learning_comparisons = {
        baseline: bootstrap_deadline_difference(
            per_method['prometa_exact'], per_method[baseline])
        for baseline in ('double_dqn', 'edf', 'spatial_greedy')
    }
    for proposed in ('double_dqn',):
        proposed_distances = np.asarray([
            row['distance'] for row in per_method[proposed]])
        for baseline in ('sequential', 'spatial_greedy', 'edf'):
            base_distances = np.asarray([
                row['distance'] for row in per_method[baseline]])
            reduction = ((base_distances - proposed_distances)
                         / base_distances)
            summaries[proposed][f'distance_reduction_vs_{baseline}'] = {
                'mean': float(np.mean(reduction)),
                'std': float(np.std(reduction, ddof=1)),
            }
    oracle = np.asarray([item['oracle_distance'] for item in scenarios])
    for proposed in ('double_dqn',):
        proposed_distances = np.asarray([
            row['distance'] for row in per_method[proposed]])
        gap = (proposed_distances - oracle) / oracle
        summaries[proposed]['distance_gap_to_oracle'] = {
            'mean': float(np.mean(gap)),
            'std': float(np.std(gap, ddof=1)),
        }
    return {
        'metadata': {
            'scenario_count': scenario_count,
            'test_seed': test_seed,
            'agent_count': len(agents),
            'state_dim': 64,
            'action_dim': 14,
            'evidence_type': 'controlled_simulation',
            'prometa_search': 'complete enumeration for 2--6 tasks',
        },
        'summary': summaries,
        'learning_comparisons': learning_comparisons,
        'scenarios': records,
    }


def main():
    global ARTIFACT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=1500)
    parser.add_argument('--scenarios', type=int, default=200)
    parser.add_argument('--seeds', default=','.join(map(str, DEFAULT_SEEDS)))
    parser.add_argument('--test-seed', type=int, default=20260719)
    parser.add_argument('--skip-train', action='store_true')
    parser.add_argument(
        '--output-dir', default=ARTIFACT_DIR,
        help='Directory for trained models and scheduling_benchmark.json.')
    args = parser.parse_args()
    ARTIFACT_DIR = os.path.abspath(args.output_dir)

    seeds = [int(value) for value in args.seeds.split(',') if value]
    model_paths = [os.path.join(
        ARTIFACT_DIR, f'cafe_dqn_seed{seed}.pth') for seed in seeds]
    if not args.skip_train:
        model_paths = train_models(seeds, args.episodes)
    agents = load_agents(model_paths)
    results = run_benchmark(agents, args.scenarios, args.test_seed)
    results['metadata']['training_seeds'] = seeds
    results['metadata']['episodes_per_seed'] = args.episodes

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    output_path = os.path.join(ARTIFACT_DIR, 'scheduling_benchmark.json')
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=2, ensure_ascii=True)
    print(json.dumps(results['summary'], indent=2))
    print(f'Benchmark written to {output_path}')


if __name__ == '__main__':
    main()
