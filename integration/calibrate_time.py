#!/usr/bin/env python3
"""
calibrate_time.py — 基于官方demo的时间校准脚本

基于 demo_cafe_service.py (已验证可正确放置杯子) 改造,
增加每步耗时记录功能, 用于校准时间预测模型。

与 rl_delivery.py --mode calibrate 的区别:
    - 使用硬编码的精确导航坐标 (与官方demo一致)
    - 简单直接的执行流程, 不依赖RL调度
    - 每步打印真实耗时

用法:
    python calibrate_time.py
"""

import os
import sys
import math
import time
import json

import rclpy

ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT_DIR)
from config import Config

sys.path.insert(0, os.path.join(ROOT_DIR, 'navigation'))
from navigator import Navigator

sys.path.insert(0, os.path.join(ROOT_DIR, 'manipulation'))
from serve import Serve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from time_predictor import TimePredictor

# ─── 目标位置 (与 demo_cafe_service.py 一致) ───
BAR_POS = (2.55, -3.0, math.radians(0))
HOME_POS = (5.0, -7.0, math.radians(180))

# 各桌位置 (从 points.txt 获取, yaw=0 面向桌子)
TABLE_POSITIONS = {
    'table1': (-0.48, -5.8, math.radians(0)),
    'table2': (1.35, -5.8, math.radians(0)),
    'table3': (2.80, -5.8, math.radians(0)),
    'table4': (-2.25, -5.8, math.radians(0)),
    'table5': (-3.70, -5.8, math.radians(0)),
    'table6': (-5.15, -5.8, math.radians(0)),
}

MAP_PATH = os.path.join(ROOT_DIR, 'navigation', 'maps', 'map.yaml')

# 校准任务列表 (单杯配送, 覆盖不同桌子)
CALIBRATE_TASKS = [
    {'table': 'table1', 'cup_type': 'ice'},
    {'table': 'table2', 'cup_type': 'hot'},
    
]


def main():
    print('\n' + '=' * 60)
    print('  时间校准脚本 (基于官方demo)')
    print('=' * 60)
    print()
    print('  使用硬编码精确坐标, 确保放置动作正确')
    print('  每步记录真实耗时, 校准时间预测模型')
    print()

    # 加载/创建时间预测器
    predictor = TimePredictor()
    history_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'time_history.json')
    if os.path.exists(history_path):
        predictor.load_history(history_path)
        print(f'[时间预测] 已加载已有数据: {history_path}')

    nav = None
    serve = None

    try:
        # 初始化导航
        print('\n[1] 初始化导航...')
        nav = Navigator(
            robot_id=Config.CHASSIS_ROBOT_ID,
            laser_topic=Config.LASER_SCAN_TOPIC,
            map_path=MAP_PATH,
            mode=Config.CHASSIS_MODE,
        )
        print('[1] 导航就绪!')

        # 初始化抓取/放置
        print('\n[2] 初始化机械臂...')
        serve = Serve(
            torso_id=Config.TORSO_ID,
            left_arm_id=Config.LEFT_ARM_ID,
            right_arm_id=Config.RIGHT_ARM_ID,
            left_gripper_id=Config.LEFT_GRIPPER_ID,
            right_gripper_id=Config.RIGHT_GRIPPER_ID,
            left_cam_topic=Config.LEFT_CAM_TOPIC,
            right_cam_topic=Config.RIGHT_CAM_TOPIC,
            mode='sim',
            cup_type='ice',
        )
        print('[2] 机械臂就绪!')

        # 执行校准任务
        for i, task in enumerate(CALIBRATE_TASKS):
            table = task['table']
            cup_type = task['cup_type']
            table_pos = TABLE_POSITIONS[table]

            print(f'\n{"=" * 60}')
            print(f'  校准任务 {i+1}/{len(CALIBRATE_TASKS)}: '
                  f'送{cup_type}咖啡到{table}')
            print(f'{"=" * 60}')

            # ── Step 1: 导航到吧台 ──
            print(f'\n  [Step 1] 导航到吧台...')
            t0 = time.time()
            start_pose = nav.get_pose()
            nav_success = nav.nav_to(*BAR_POS)
            nav_duration = time.time() - t0

            if start_pose[0] is not None:
                dist = math.sqrt(
                    (BAR_POS[0] - start_pose[0]) ** 2 +
                    (BAR_POS[1] - start_pose[1]) ** 2
                )
                predictor.record_navigation('home', 'bar', nav_duration, dist)
                speed = dist / max(nav_duration, 0.01)
                print(f'  [时间采集] home→bar: {nav_duration:.1f}s, '
                      f'{dist:.2f}m, 速度={speed:.3f}m/s')

            if not nav_success:
                print('  [WARN] 导航到吧台失败, 跳过此任务')
                continue

            # ── Step 2: 抓取杯子 ──
            print(f'\n  [Step 2] 抓取{cup_type}咖啡...')
            t0 = time.time()
            grab_success = serve.take_cup()
            grab_duration = time.time() - t0

            if grab_success and grab_duration > 5.0:
                predictor.record_grab(grab_duration)
                print(f'  [时间采集] 抓取耗时: {grab_duration:.1f}s ✓')
            else:
                print(f'  [时间采集] 抓取耗时: {grab_duration:.1f}s (失败, 不记录)')

            if not grab_success:
                print('  [WARN] 抓取失败, 跳过此任务')
                # 回到待命位置
                nav.nav_to(*HOME_POS)
                continue

            time.sleep(1)

            # ── Step 3: 导航到桌旁 ──
            print(f'\n  [Step 3] 导航到{table}...')
            t0 = time.time()
            start_pose = nav.get_pose()
            nav_success = nav.nav_to(*table_pos)
            nav_duration = time.time() - t0

            if start_pose[0] is not None:
                dist = math.sqrt(
                    (table_pos[0] - start_pose[0]) ** 2 +
                    (table_pos[1] - start_pose[1]) ** 2
                )
                predictor.record_navigation('bar', table, nav_duration, dist)
                speed = dist / max(nav_duration, 0.01)
                print(f'  [时间采集] bar→{table}: {nav_duration:.1f}s, '
                      f'{dist:.2f}m, 速度={speed:.3f}m/s')

            if not nav_success:
                print('  [WARN] 导航到桌旁失败, 继续尝试放置...')

            # ── Step 4: 放置杯子 ──
            print(f'\n  [Step 4] 放置杯子到{table}...')
            t0 = time.time()
            place_success = serve.place_cup()
            place_duration = time.time() - t0

            if place_success and 5.0 < place_duration < 120.0:
                predictor.record_place(table, place_duration)
                print(f'  [时间采集] 放置耗时: {place_duration:.1f}s ✓')
            else:
                reason = '未成功' if not place_success else '耗时异常(>120s)'
                print(f'  [时间采集] 放置耗时: {place_duration:.1f}s ({reason}, 不记录)')

            time.sleep(1)

            # ── Step 5: 返回待命位置 ──
            print(f'\n  [Step 5] 返回待命位置...')
            t0 = time.time()
            start_pose = nav.get_pose()
            nav.nav_to(*HOME_POS)
            nav_duration = time.time() - t0

            if start_pose[0] is not None:
                dist = math.sqrt(
                    (HOME_POS[0] - start_pose[0]) ** 2 +
                    (HOME_POS[1] - start_pose[1]) ** 2
                )
                predictor.record_navigation(table, 'home', nav_duration, dist)
                speed = dist / max(nav_duration, 0.01)
                print(f'  [时间采集] {table}→home: {nav_duration:.1f}s, '
                      f'{dist:.2f}m, 速度={speed:.3f}m/s')

            print(f'\n  ✓ 校准任务 {i+1} 完成!')

        # 打印校准结果
        print(f'\n{"=" * 60}')
        print(f'  校准结果:')
        print(f'{"=" * 60}')

        stats = predictor._stats
        nav_keys = [k for k in stats if k.startswith('navigate:') and k != 'navigate:*']
        if nav_keys:
            nav_records = [stats[k] for k in nav_keys if stats[k].count > 0]
            if nav_records:
                total_count = sum(s.count for s in nav_records)
                all_records = predictor._all_records
                total_dist = sum(r.distance for r in all_records if r.action == 'navigate')
                total_time = sum(s.mean * s.count for s in nav_records)
                avg_speed = total_dist / max(total_time, 0.01) if total_time > 0 else 0
                print(f'  导航: {len(nav_keys)}条路径, {total_count}次记录, '
                      f'平均速度={avg_speed:.4f}m/s')

        grab_keys = [k for k in stats if k.startswith('grab:') and k != 'grab:*']
        if grab_keys:
            grab_records = [stats[k] for k in grab_keys if stats[k].count > 0]
            if grab_records:
                total_count = sum(s.count for s in grab_records)
                avg_grab = sum(s.mean * s.count for s in grab_records) / max(total_count, 1)
                print(f'  抓取: {avg_grab:.1f}s ({total_count}次)')

        place_keys = [k for k in stats if k.startswith('place:') and k != 'place:*']
        if place_keys:
            place_records = [stats[k] for k in place_keys if stats[k].count > 0]
            if place_records:
                total_count = sum(s.count for s in place_records)
                avg_place = sum(s.mean * s.count for s in place_records) / max(total_count, 1)
                print(f'  放置: {avg_place:.1f}s ({total_count}次)')

    except KeyboardInterrupt:
        print('\n[INFO] 用户中断, 保存已有数据...')
    except Exception as e:
        print(f'[ERROR] {e}')
        import traceback
        traceback.print_exc()
    finally:
        # 保存校准数据
        predictor.save_history(history_path)
        print(f'\n[时间预测] 校准数据已保存到 {history_path}')

        if serve:
            serve.shutdown()
        if nav:
            nav.shutdown()


if __name__ == '__main__':
    rclpy.init()
    try:
        main()
    finally:
        rclpy.shutdown()
