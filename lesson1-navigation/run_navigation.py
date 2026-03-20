#!/usr/bin/env python3
"""
run_navigation.py - 自主导航脚本
============================================================================

加载已有地图，启动完整 Nav2 导航栈进行自主导航。

前置条件:
  将地图文件放入固定目录:
    src/cafe_robot_nav/maps/map.yaml
    src/cafe_robot_nav/maps/map.pgm

使用:
  python3 run_navigation.py
  # 启动后在另一个终端发送导航目标:
  #   ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  #     "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 1.0, y: 2.0}}}}"
  #
  # 按 Ctrl+C 退出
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

# 需要清理的 Nav2 进程名
NAV2_PROCESS_NAMES = [
    'controller_server', 'planner_server', 'behavior_server',
    'bt_navigator', 'map_server', 'amcl', 'lifecycle_manager',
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


def kill_existing_nav2():
    """杀掉所有残留的 Nav2 进程，避免重复 action server。"""
    for name in NAV2_PROCESS_NAMES:
        subprocess.run(['pkill', '-f', name],
                       capture_output=True)
    time.sleep(2)


def launch(cmd, **kwargs):
    p = subprocess.Popen(cmd, **kwargs)
    processes.append(p)
    return p


def wait_for_node(node_name, timeout=30):
    """等待节点出现在 ROS2 graph 中。"""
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
        print(f'或手动复制到: {os.path.dirname(MAP_FILE)}/')
        sys.exit(1)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print('============================================')
    print('Nav2 自主导航')
    print(f'地图: {MAP_FILE}')
    print('============================================')

    # ------------------------------------------------------------------
    # Step 0: 清理残留进程
    # ------------------------------------------------------------------
    print('\n[0/4] Killing leftover Nav2 processes...')
    kill_existing_nav2()

    # ------------------------------------------------------------------
    # Step 1: topic_bridge
    # ------------------------------------------------------------------
    print('[1/4] Starting Topic Bridge...')
    launch([sys.executable, 'topic_bridge.py'], cwd=SCRIPTS_DIR)
    time.sleep(3)

    # ------------------------------------------------------------------
    # Step 2: 启动所有 Nav2 节点 (不做 lifecycle 转换)
    # ------------------------------------------------------------------
    print('[2/4] Launching all Nav2 nodes...')

    launch(['ros2', 'run', 'nav2_map_server', 'map_server',
            '--ros-args', '-p', f'yaml_filename:={MAP_FILE}'])

    launch(['ros2', 'run', 'nav2_amcl', 'amcl',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_controller', 'controller_server',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_planner', 'planner_server',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_behaviors', 'behavior_server',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_bt_navigator', 'bt_navigator',
            '--ros-args', '--params-file', NAV2_PARAMS])

    # ------------------------------------------------------------------
    # Step 3: 等待所有节点出现
    # ------------------------------------------------------------------
    print('[3/4] Waiting for all nodes...')
    all_nodes = [
        'map_server', 'amcl', 'controller_server',
        'planner_server', 'behavior_server', 'bt_navigator',
    ]
    for name in all_nodes:
        wait_for_node(f'/{name}')
        print(f'  /{name} ready')

    # ------------------------------------------------------------------
    # Step 4: 用 lifecycle_manager 统一激活所有节点
    # ------------------------------------------------------------------
    print('[4/4] Starting lifecycle_manager (autostart)...')
    node_names_str = str(all_nodes)
    launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-p', 'autostart:=true',
            '-p', f'node_names:={node_names_str}',
            '-p', 'bond_timeout:=0.0'])

    # 等待 lifecycle_manager 完成激活
    wait_for_node('/lifecycle_manager')
    time.sleep(10)

    # ------------------------------------------------------------------
    # Step 5: AMCL 激活后，用实际 odom 位置设置初始位姿
    # 必须在 lifecycle 激活之后，否则 AMCL 会丢弃 /initialpose
    # ------------------------------------------------------------------
    print('[5/5] Setting initial pose from /odom topic...')
    try:
        # 从 topic_bridge 发布的 /odom 读取当前位置（避免创建第二个 SDK 实例）
        result = subprocess.run(
            ['ros2', 'topic', 'echo', '/odom', '--once'],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            import yaml
            odom_msg = yaml.safe_load(result.stdout)
            pos = odom_msg['pose']['pose']['position']
            ori = odom_msg['pose']['pose']['orientation']
            x, y = pos['x'], pos['y']
            oz, ow = ori['z'], ori['w']
            yaw = math.atan2(2.0 * ow * oz, 1.0 - 2.0 * oz * oz)
            print(f'  Robot at ({x:.2f}, {y:.2f}), yaw={yaw:.2f}')
            # AMCL 已激活，发布初始位姿
            pose_msg = json.dumps({
                "header": {"frame_id": "map"},
                "pose": {"pose": {
                    "position": {"x": x, "y": y, "z": 0.0},
                    "orientation": {"x": 0.0, "y": 0.0, "z": oz, "w": ow}
                }, "covariance": [0.0]*36}
            })
            subprocess.run([
                'ros2', 'topic', 'pub', '--once',
                '/initialpose',
                'geometry_msgs/msg/PoseWithCovarianceStamped',
                pose_msg,
            ], capture_output=True, timeout=10)
            time.sleep(2)  # 等待 AMCL 收敛
            print('  Initial pose set.')
    except Exception as e:
        print(f'  WARNING: Could not set initial pose: {e}')

    # ------------------------------------------------------------------
    # 完成
    # ------------------------------------------------------------------
    print('\n============================================')
    print('Nav2 导航已就绪!')
    print('============================================')
    print()
    print('Press Ctrl+C to stop...')

    while True:
        for p in processes:
            if p.poll() is not None:
                cleanup()
        time.sleep(1)


if __name__ == '__main__':
    main()

    
