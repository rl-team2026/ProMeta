import json
import os
import sys
import tempfile
import unittest

import numpy as np


INTEGRATION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if INTEGRATION_DIR not in sys.path:
    sys.path.insert(0, INTEGRATION_DIR)

from rl_agent import CafeRLEnv, DQNAgent, DeliveryTask, HAS_TORCH
from task_planner import TaskPlanner
from time_predictor import TimePredictor
from dynamic_simulation_benchmark import (
    DurationModel, REGIMES, enumerate_plans, generate_tasks,
    select_plan, simulate_mission)
from scalable_simulation_benchmark import (
    DurationModel as ScalableDurationModel,
    generate_tasks as generate_scalable_tasks,
    load_maps,
    score_evaluation,
    select_plan as select_scalable_plan,
)
from validate_duration_history import fit_models, split_by_action


class CafeEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = CafeRLEnv(max_steps=30)
        self.tasks = [
            DeliveryTask(0, 'hot', 1, deadline=70),
            DeliveryTask(1, 'ice', 3, deadline=55),
        ]

    def test_state_and_explicit_pickup_actions(self):
        state = self.env.reset(self.tasks)
        self.assertEqual(state.shape, (64,))
        self.assertEqual(self.env.action_dim, 14)
        np.testing.assert_array_equal(
            np.flatnonzero(self.env.get_action_mask()), [1])

        self.env.step(1)
        mask = self.env.get_action_mask()
        self.assertTrue(mask[8])
        self.assertTrue(mask[10])

        self.env.step(8)
        mask = self.env.get_action_mask()
        self.assertTrue(mask[2])
        self.assertTrue(mask[10])
        self.env.step(10)
        self.assertEqual(len(self.env.carried_cups), 2)
        self.assertFalse(self.env.get_action_mask()[8:].any())

    def test_greedy_fallback_batches_two_orders(self):
        planner = TaskPlanner()
        plan = planner.schedule_with_rl(self.tasks)
        grab_steps = [step for step in plan.steps if step.action == 'grab']
        self.assertEqual(len(grab_steps), 1)
        self.assertTrue(grab_steps[0].metadata['dual'])
        self.assertEqual(len(grab_steps[0].metadata['orders']), 2)


@unittest.skipUnless(HAS_TORCH, 'PyTorch is unavailable')
class DQNMaskTests(unittest.TestCase):
    def test_masked_double_dqn_update_is_finite(self):
        env = CafeRLEnv(max_steps=20)
        agent = DQNAgent(
            state_dim=env.state_dim,
            action_dim=env.action_dim,
            batch_size=8,
        )
        for _ in range(12):
            state = env.reset([
                DeliveryTask(0, 'hot', 1),
                DeliveryTask(1, 'ice', 4),
            ])
            action = int(np.flatnonzero(env.get_action_mask())[0])
            next_state, reward, done, _info = env.step(action)
            agent.store_transition(
                state, action, reward, next_state, done,
                env.get_action_mask())
        loss = agent.update()
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))


class TimeHistoryTests(unittest.TestCase):
    def test_load_rebuilds_samples_before_online_update(self):
        records = [
            {'action': 'grab', 'from_loc': 'bar', 'to_loc': 'bar',
             'duration': value, 'distance': 0.0, 'timestamp': index}
            for index, value in enumerate((10.0, 12.0, 14.0))
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'history.json')
            with open(path, 'w', encoding='utf-8') as handle:
                json.dump({'stats': {}, 'records': records}, handle)
            predictor = TimePredictor(path)
            self.assertEqual(predictor._stats['grab:bar->bar'].count, 3)
            predictor.record_grab(16.0)
            stats = predictor._stats['grab:bar->bar']
            self.assertEqual(stats.count, 4)
            self.assertAlmostEqual(stats.mean, 13.0)


class DynamicSimulationTests(unittest.TestCase):
    def test_enumerated_plans_respect_capacity(self):
        plans = enumerate_plans((0, 1, 2, 3), 2)
        self.assertTrue(plans)
        for plan in plans:
            self.assertTrue(all(1 <= len(batch) <= 2 for batch in plan))
            flattened = [task_id for batch in plan for task_id in batch]
            self.assertEqual(sorted(flattened), [0, 1, 2, 3])

    def test_spatial_baseline_fills_available_capacity(self):
        tasks = generate_tasks(REGIMES[0], 17)
        available = tasks[:3]
        plan, _evaluation = select_plan(
            'spatial', available, 0.0, DurationModel(False), 2)
        self.assertEqual(len(plan[0]), 2)

    def test_mission_realization_is_reproducible(self):
        tasks = generate_tasks(REGIMES[2], 23)
        first = simulate_mission(tasks, REGIMES[2], 29, 'prometa')
        second = simulate_mission(tasks, REGIMES[2], 29, 'prometa')
        self.assertEqual(first['completion_times'], second['completion_times'])
        self.assertEqual(first['decisions'], second['decisions'])


class ScalableBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fit_path = os.path.join(
            INTEGRATION_DIR, 'artifacts', 'revision', 'duration_fit.json')
        with open(fit_path, encoding='utf-8') as handle:
            cls.fit = json.load(handle)

    def test_solomon_maps_load_all_customers(self):
        maps = {item.name: item for item in load_maps()}
        for name in ('C101', 'R101', 'RC101'):
            self.assertEqual(len(maps[name].customers), 100)
            self.assertGreater(maps[name].distance('depot', '1'), 0.0)

    def test_scalable_plan_covers_fifty_tasks(self):
        map_data = next(item for item in load_maps() if item.name == 'RC101')
        tasks = generate_scalable_tasks(map_data, 50, 123, self.fit)
        plan, _evaluation = select_scalable_plan(
            'prometa', tasks, 0.0, ScalableDurationModel(self.fit), map_data)
        flattened = [task_id for batch in plan for task_id in batch]
        self.assertEqual(sorted(flattened), list(range(50)))
        self.assertTrue(all(1 <= len(batch) <= 2 for batch in plan))

    def test_approximate_score_does_not_exceed_exact_score(self):
        map_data = next(item for item in load_maps() if item.name == 'Cafe')
        tasks = generate_scalable_tasks(
            map_data, 6, 321, self.fit, release_factor=0.0)
        model = ScalableDurationModel(self.fit)
        _exact_plan, exact_eval = select_scalable_plan(
            'prometa', tasks, 0.0, model, map_data, exact=True)
        _approx_plan, approx_eval = select_scalable_plan(
            'prometa', tasks, 0.0, model, map_data)
        self.assertLessEqual(
            score_evaluation(approx_eval, tasks)[0],
            score_evaluation(exact_eval, tasks)[0] + 1e-10)

    def test_duration_split_is_action_stratified(self):
        rows = []
        for action in ('navigate', 'grab', 'place'):
            rows.extend({
                'action': action, 'duration': float(index + 1),
                'distance': 1.0 if action == 'navigate' else 0.0,
                'timestamp': float(index),
            } for index in range(10))
        train, test = split_by_action(rows)
        self.assertEqual(len(train), 21)
        self.assertEqual(len(test), 9)
        models = fit_models(train)
        self.assertGreater(models['navigation_speed_mps'], 0.0)


if __name__ == '__main__':
    unittest.main()
