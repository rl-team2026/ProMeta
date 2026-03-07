#!/usr/bin/env python3
"""
run_mapping.py - SLAM 建图脚本
============================================================================

一键启动建图所需的全部节点，用键盘遥控机器人遍历环境。
退出时自动将地图保存到 src/cafe_robot_nav/maps_temp/map (.yaml + .pgm)。

启动的节点:
  1. topic_bridge.py           → /scan, /odom, TF(odom→base_link)
  2. async_slam_toolbox_node   → /map, TF(map→odom)
  3. teleop_twist_keyboard     → 键盘控制 (前台运行，接收键盘输入)

操作:
  python3 run_mapping.py
  # 用键盘遥控机器人遍历整个环境
  # 按 Ctrl+C 退出 → 地图自动保存
============================================================================
"""

import os
import subprocess
import sys
import time

# ============================================================================
# 路径常量
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'scripts')
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'config')
MAPS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'maps_temp')
SLAM_CONFIG = os.path.join(CONFIG_DIR, 'slam_toolbox.yaml')

# 地图保存路径 (固定)
MAP_PATH = os.path.join(MAPS_DIR, 'map')

# 导入 Config 获取 CMD_VEL_TOPIC (teleop 直接发给 rabo)
sys.path.insert(0, SCRIPTS_DIR)
from config import Config

# 建图相关进程名 (用于清除残留)
MAPPING_PROCESS_NAMES = [
    'async_slam_toolbox_node',
    'slam_toolbox',
    'topic_bridge',
]

# 后台子进程列表
bg_processes = []


def kill_existing_processes():
    """终止残留的建图相关进程，避免多个发布者导致地图闪烁。"""
    print('清除残留进程...')
    for name in MAPPING_PROCESS_NAMES:
        subprocess.run(['pkill', '-f', name], capture_output=True)
    time.sleep(2)
    print('  Done.')


def cleanup():
    """终止所有后台进程。"""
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
    """自动保存地图到固定路径。"""
    os.makedirs(MAPS_DIR, exist_ok=True)
    print(f'\n正在保存地图: {MAP_PATH}')
    result = subprocess.run(
        ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', MAP_PATH],
        capture_output=True, text=True
    )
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
        if result.returncode == 0 and 'Transitioning' not in result.stdout.lower() or 'successful' in result.stdout.lower():
            print(f'  {node} -> {transition} OK')
            return True
        # 检查是否已经处于目标状态之后 (例如已经 active 就不需要再 activate)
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
    if not os.path.exists(SLAM_CONFIG):
        print(f'ERROR: SLAM config not found: {SLAM_CONFIG}')
        sys.exit(1)

    print('============================================')
    print('SLAM 建图')
    print(f'地图将保存到: {MAP_PATH}.yaml')
    print('============================================')

    # ------------------------------------------------------------------
    # Step 0: 清除残留进程
    # 避免多个 SLAM / topic_bridge 进程同时发布导致地图闪烁
    # ------------------------------------------------------------------
    kill_existing_processes()

    # ------------------------------------------------------------------
    # Step 1: 启动 topic_bridge (后台)
    # 桥接 rabo 话题到 Nav2 标准话题，时间戳改写为系统时钟
    # ------------------------------------------------------------------
    print('\n[1/3] Starting Topic Bridge...')
    bg_processes.append(
        subprocess.Popen([sys.executable, 'topic_bridge.py'], cwd=SCRIPTS_DIR)
    )
    time.sleep(3)

    # ------------------------------------------------------------------
    # Step 2: 启动 SLAM Toolbox (后台)
    # 订阅 /scan + /odom，输出 /map 和 TF(map→odom)
    # ------------------------------------------------------------------
    print('[2/3] Starting SLAM Toolbox...')
    bg_processes.append(
        subprocess.Popen([
            'ros2', 'run', 'slam_toolbox', 'async_slam_toolbox_node',
            '--ros-args', '--params-file', SLAM_CONFIG,
        ])
    )
    time.sleep(5)

    # SLAM Toolbox 使用 managed lifecycle，需要手动激活 (带重试)
    print('  Activating SLAM Toolbox lifecycle...')
    lifecycle_set('/slam_toolbox', 'configure')
    lifecycle_set('/slam_toolbox', 'activate')

    # ------------------------------------------------------------------
    # Step 3: 启动 teleop 键盘遥控 (前台，阻塞)
    # 速度命令直接发到 rabo cmd_vel_diff 话题
    # ------------------------------------------------------------------
    print('[3/3] Starting teleop...\n')
    print('使用键盘遥控机器人遍历环境，按 Ctrl+C 退出并自动保存地图\n')
    try:
        subprocess.run([
            'ros2', 'run', 'teleop_twist_keyboard', 'teleop_twist_keyboard',
            '--ros-args', '-r', f'cmd_vel:={Config.CMD_VEL_TOPIC}',
        ])
    except KeyboardInterrupt:
        pass

    # ------------------------------------------------------------------
    # 退出: 自动保存地图，然后清理
    # ------------------------------------------------------------------
    save_map()
    cleanup()
    print('Done.')


if __name__ == '__main__':
    main()
