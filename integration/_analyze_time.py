#!/usr/bin/env python3
"""分析各策略的预测耗时，找到边界zone。"""
from time_predictor import TimePredictor
from task_planner import TaskPlanner, DeliveryTask
from scene_model import SceneModel
import math

POINTS_FILE = 'points.txt'
scene = SceneModel(points_file=POINTS_FILE)
scene.build_graph()
planner = TaskPlanner(scene_model=scene, rl_agent=None)

test_cases = [
    ("同侧2桌", [DeliveryTask(0, 'ice', 2), DeliveryTask(1, 'hot', 3)]),
    ("异侧2桌", [DeliveryTask(0, 'hot', 1), DeliveryTask(1, 'ice', 6)]),
    ("混合3桌", [DeliveryTask(0, 'ice', 2), DeliveryTask(1, 'hot', 3), DeliveryTask(2, 'ice', 5)]),
    ("同侧3桌", [DeliveryTask(0, 'hot', 1), DeliveryTask(1, 'ice', 2), DeliveryTask(2, 'hot', 3)]),
]

predictor = TimePredictor()

for name, tasks in test_cases:
    print(f'\n=== {name} ===')
    strategies = planner.compare_strategies(tasks, 'home')
    for sname, plan in strategies.items():
        subtasks = []
        prev_loc = 'home'
        for step in plan.steps:
            if step.action == 'navigate':
                subtasks.append(('navigate', prev_loc, step.target))
                prev_loc = step.target
            elif step.action == 'grab':
                subtasks.append(('grab', 'bar', 'bar'))
            elif step.action == 'place':
                subtasks.append(('place', prev_loc, prev_loc))
        if subtasks:
            mean, std = predictor.predict_task_duration(subtasks)
            z_90 = 1.28
            deadline_90 = mean + z_90 * std
            print(f'  [{sname}] mean={mean:.1f}s, std={std:.1f}s')
            print(f'    P=50% deadline={mean:.1f}s, P=90% deadline={deadline_90:.1f}s')
            print(f'    边界zone: {mean:.1f}s ~ {deadline_90:.1f}s')
