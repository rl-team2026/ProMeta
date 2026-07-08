#!/usr/bin/env python3
"""
Nav2 导航脚本
用法：python3 navigation.py [--goal NAME] [--all] [--list]
"""

import os
import sys
import math
import yaml
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config
from navigator import Navigator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAP_YAML = os.path.join(BASE_DIR, 'maps', 'map.yaml')
GOALS_FILE = os.path.join(BASE_DIR, 'config', 'goals.yaml')


def load_goals():
    if not os.path.exists(GOALS_FILE):
        print(f'[ERROR] 目标文件不存在: {GOALS_FILE}')
        print('请先运行 set_goals.py 设定目标点')
        return []
    with open(GOALS_FILE, 'r') as f:
        data = yaml.safe_load(f)
        return data.get('goals', []) if data else []


def main():
    parser = argparse.ArgumentParser(description='Nav2 导航')
    parser.add_argument('--goal', type=str, help='导航到指定目标名称')
    parser.add_argument('--all', action='store_true', help='按顺序导航所有目标')
    parser.add_argument('--list', action='store_true', help='列出所有目标')
    args = parser.parse_args()

    goals = load_goals()
    if not goals:
        return

    if args.list:
        print(f'目标点 ({len(goals)} 个):')
        for i, g in enumerate(goals):
            print(f'  [{i}] {g["name"]:12s}  '
                  f'x={g["x"]:+.3f}  y={g["y"]:+.3f}  '
                  f'yaw={math.degrees(g["yaw"]):+.1f}°')
        return

    # 确定导航目标
    if args.goal:
        nav_goals = [g for g in goals if g['name'] == args.goal]
        if not nav_goals:
            print(f'[ERROR] 未找到目标: {args.goal}')
            print('可用:', ', '.join(g['name'] for g in goals))
            return
    elif args.all:
        nav_goals = goals
    else:
        print('可用目标:')
        for i, g in enumerate(goals):
            print(f'  [{i}] {g["name"]}  ({g["x"]:+.3f}, {g["y"]:+.3f})')
        try:
            idx = int(input('选择目标编号: '))
            nav_goals = [goals[idx]]
        except (ValueError, IndexError):
            print('[ERROR] 无效选择')
            return

    nav = None
    try:
        nav = Navigator(
            robot_id=Config.CHASSIS_ROBOT_ID,
            laser_topic=Config.LASER_SCAN_TOPIC,
            map_path=MAP_YAML,
            mode=Config.CHASSIS_MODE,
        )

        for i, goal in enumerate(nav_goals):
            print(f'\n{"="*50}')
            print(f'  目标 [{i+1}/{len(nav_goals)}]: {goal["name"]}')
            print(f'  位置: x={goal["x"]:+.3f}  y={goal["y"]:+.3f}  '
                  f'yaw={math.degrees(goal["yaw"]):+.1f}°')
            print(f'{"="*50}')

            success = nav.nav_to(goal['x'], goal['y'], goal['yaw'])
            print(f'[{"OK" if success else "WARN"}] '
                  f'{"已到达" if success else "未能到达"}: {goal["name"]}')

            if i < len(nav_goals) - 1:
                print('[INFO] 3s 后前往下一目标 ...')
                import time
                time.sleep(3)

        print('\n[OK] 所有导航任务完成!')

    except KeyboardInterrupt:
        print('\n[INFO] Ctrl+C 中断')
    except Exception as e:
        print(f'[ERROR] {e}')
    finally:
        if nav:
            nav.shutdown()


if __name__ == '__main__':
    main()
