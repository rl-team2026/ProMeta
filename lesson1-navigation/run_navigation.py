#!/usr/bin/env python3
"""
run_navigation.py - 启动定位基础设施
============================================================================

启动 topic_bridge (激光/里程计/TF) 和 AMCL 定位。
底盘控制由 run_goals.py 通过 SDK 直接执行。

使用:
  python3 run_navigation.py
  # 然后在另一个终端:
  python3 run_goals.py
============================================================================
"""

import json
import math
import os
import signal
import subprocess
import sys
import time

# ============================================================================
# 路径常量
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'scripts')
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'config')
NAV2_PARAMS = os.path.join(CONFIG_DIR, 'nav2_params.yaml')
MAP_FILE = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'maps', 'map.yaml')

# 需要清理的进程名
PROCESS_NAMES = [
    'map_server', 'amcl', 'planner_server', 'lifecycle_manager', 'topic_bridge',
]

processes = []


def cleanup(signum=None, frame=None):
    print('\nStopping all nodes...')
    for p in reversed(processes):
        try:
            p.terminate()
        except Exception:
            pass
    for p in processes:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
    print('Done.')
    sys.exit(0)


def kill_existing():
    for name in PROCESS_NAMES:
        subprocess.run(['pkill', '-f', name], capture_output=True)
    time.sleep(2)


def launch(cmd, **kwargs):
    p = subprocess.Popen(cmd, **kwargs)
    processes.append(p)
    return p


def wait_for_node(node_name, timeout=30):
    for _ in range(timeout):
        r = subprocess.run(['ros2', 'node', 'list'],
                           capture_output=True, text=True)
        if node_name in r.stdout:
            return True
        time.sleep(1)
    print(f'  WARNING: node {node_name} not found after {timeout}s')
    return False


def main():
    if not os.path.exists(MAP_FILE):
        print(f'ERROR: 地图文件不存在: {MAP_FILE}')
        print(f'请先建图: python3 run_mapping.py')
        sys.exit(1)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print('============================================')
    print('定位基础设施')
    print(f'地图: {MAP_FILE}')
    print('============================================')

    # Step 0: 清理残留进程
    print('\n[1/4] Killing leftover processes...')
    kill_existing()

    # Step 1: topic_bridge (激光/里程计/TF)
    print('[2/4] Starting Topic Bridge...')
    launch([sys.executable, 'topic_bridge.py'], cwd=SCRIPTS_DIR)
    time.sleep(3)

    # Step 2: map_server + AMCL + planner_server
    print('[3/4] Starting map_server + AMCL + planner_server...')
    launch(['ros2', 'run', 'nav2_map_server', 'map_server',
            '--ros-args', '-p', f'yaml_filename:={MAP_FILE}'])
    launch(['ros2', 'run', 'nav2_amcl', 'amcl',
            '--ros-args', '--params-file', NAV2_PARAMS])
    launch(['ros2', 'run', 'nav2_planner', 'planner_server',
            '--ros-args', '--params-file', NAV2_PARAMS])

    wait_for_node('/map_server')
    wait_for_node('/amcl')
    wait_for_node('/planner_server')
    print('  /map_server ready')
    print('  /amcl ready')
    print('  /planner_server ready')

    # Step 3: lifecycle 激活
    print('[4/4] Activating nodes...')
    all_nodes = ['map_server', 'amcl', 'planner_server']
    node_names_str = str(all_nodes)
    launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-p', 'autostart:=true',
            '-p', f'node_names:={node_names_str}',
            '-p', 'bond_timeout:=0.0'])

    wait_for_node('/lifecycle_manager')
    time.sleep(5)

    # Step 4: 设置 AMCL 初始位姿 (重试多次确保 AMCL 接收)
    print('Setting initial pose from /odom...')
    try:
        import yaml
        result = subprocess.run(
            ['ros2', 'topic', 'echo', '/odom', '--once'],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            odom_msg = yaml.safe_load(result.stdout)
            pos = odom_msg['pose']['pose']['position']
            ori = odom_msg['pose']['pose']['orientation']
            x, y = pos['x'], pos['y']
            oz, ow = ori['z'], ori['w']
            yaw = math.atan2(2.0 * ow * oz, 1.0 - 2.0 * oz * oz)
            print(f'  Robot at ({x:.2f}, {y:.2f}), yaw={math.degrees(yaw):.0f}°')
            pose_msg = json.dumps({
                "header": {"frame_id": "map"},
                "pose": {"pose": {
                    "position": {"x": x, "y": y, "z": 0.0},
                    "orientation": {"x": 0.0, "y": 0.0, "z": oz, "w": ow}
                }, "covariance": [0.0]*36}
            })
            # 重复发布 3 次，间隔 2 秒，确保 AMCL 已 active 时能收到
            for attempt in range(3):
                subprocess.run([
                    'ros2', 'topic', 'pub', '--once',
                    '/initialpose',
                    'geometry_msgs/msg/PoseWithCovarianceStamped',
                    pose_msg,
                ], capture_output=True, timeout=10)
                time.sleep(2)
            print('  Initial pose set.')
    except Exception as e:
        print(f'  WARNING: Could not set initial pose: {e}')

    print('\n============================================')
    print('定位 + 路径规划就绪! 在另一个终端运行:')
    print('  python3 run_goals.py')
    print('============================================')
    print('\nPress Ctrl+C to stop...')

    while True:
        for p in processes:
            if p.poll() is not None:
                cleanup()
        time.sleep(1)


if __name__ == '__main__':
    main()
