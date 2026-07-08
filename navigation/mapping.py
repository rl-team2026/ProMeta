#!/usr/bin/env python3
"""
SLAM 建图脚本
功能：topic_bridge + slam_toolbox + 键盘遥控建图
用法：python3 mapping.py

启动的节点：
  1. topic_bridge.py         → /scan, /odom, TF(odom→base_link)
  2. async_slam_toolbox_node → /map, TF(map→odom)
  3. teleop_twist_keyboard   → 键盘控制 (/cmd_vel → CmdVelBridge → 底盘SDK)

操作：用键盘遥控机器人遍历环境，按 Ctrl+C 退出自动保存地图
"""

import os
import sys
import time
import subprocess

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config

# ─── 参数 ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SLAM_PARAMS = os.path.join(BASE_DIR, 'config', 'slam_params.yaml')
MAP_SAVE_DIR = os.path.join(BASE_DIR, 'maps')
MAP_PATH = os.path.join(MAP_SAVE_DIR, 'map')

# 需要清理的进程名
MAPPING_PROCESS_NAMES = [
    'async_slam_toolbox_node', 'slam_toolbox', 'topic_bridge',
]

bg_processes = []


def kill_existing():
    print('清除残留进程...')
    for name in MAPPING_PROCESS_NAMES:
        subprocess.run(['pkill', '-f', name], capture_output=True)
    time.sleep(2)


def cleanup():
    for p in reversed(bg_processes):
        try:
            p.terminate()
        except Exception:
            pass
    for p in bg_processes:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()


def save_map():
    os.makedirs(MAP_SAVE_DIR, exist_ok=True)
    print(f'\n正在保存地图: {MAP_PATH}')
    result = subprocess.run(
        ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', MAP_PATH],
        capture_output=True, text=True)
    if result.returncode == 0:
        print(f'地图已保存:')
        print(f'  {MAP_PATH}.yaml')
        print(f'  {MAP_PATH}.pgm')
    else:
        print(f'地图保存失败: {result.stderr}')


def lifecycle_set(node, transition, retries=10, interval=2):
    """调用 ROS2 lifecycle 状态转换，自动重试直到成功。"""
    for i in range(retries):
        result = subprocess.run(
            ['ros2', 'lifecycle', 'set', node, transition],
            capture_output=True, text=True)
        if result.returncode == 0:
            print(f'  {node} -> {transition} OK')
            return True
        get_result = subprocess.run(
            ['ros2', 'lifecycle', 'get', node],
            capture_output=True, text=True)
        if transition == 'configure' and 'inactive' in get_result.stdout:
            print(f'  {node} -> {transition} OK')
            return True
        if transition == 'activate' and 'active [3]' in get_result.stdout:
            print(f'  {node} -> {transition} OK')
            return True
        time.sleep(interval)
    print(f'  WARNING: {node} -> {transition} failed after {retries} retries')
    return False


def main():
    if not os.path.exists(SLAM_PARAMS):
        print(f'ERROR: SLAM config not found: {SLAM_PARAMS}')
        sys.exit(1)

    print('============================================')
    print('SLAM 建图')
    print(f'地图将保存到: {MAP_PATH}.yaml')
    print('============================================')

    # Step 0: 清除残留
    kill_existing()

    # Step 1: 启动 topic_bridge
    print('\n[1/3] Starting Topic Bridge...')
    bg_processes.append(
        subprocess.Popen([
            sys.executable, 'topic_bridge.py',
            '--robot-id', Config.CHASSIS_ROBOT_ID,
            '--laser-topic', Config.LASER_SCAN_TOPIC,
            '--mode', Config.CHASSIS_MODE,
        ], cwd=BASE_DIR))
    time.sleep(3)

    # Step 2: 启动 SLAM Toolbox
    print('[2/3] Starting SLAM Toolbox...')
    bg_processes.append(
        subprocess.Popen([
            'ros2', 'run', 'slam_toolbox', 'async_slam_toolbox_node',
            '--ros-args', '--params-file', SLAM_PARAMS,
        ]))
    time.sleep(5)

    print('  Activating SLAM Toolbox lifecycle...')
    lifecycle_set('/slam_toolbox', 'configure')
    lifecycle_set('/slam_toolbox', 'activate')

    # Step 3: 启动 teleop 键盘遥控 (前台阻塞)
    print('[3/3] Starting teleop...\n')
    print('使用键盘遥控机器人遍历环境，按 Ctrl+C 退出并自动保存地图\n')
    try:
        subprocess.run([
            'ros2', 'run', 'teleop_twist_keyboard', 'teleop_twist_keyboard',
        ])
    except KeyboardInterrupt:
        pass

    # 退出: 自动保存地图
    save_map()
    cleanup()
    print('Done.')


if __name__ == '__main__':
    main()
