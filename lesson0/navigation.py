#!/usr/bin/env python3
"""
Nav2 导航脚本
功能：topic_bridge + map_server + AMCL + Nav2 全栈 + 目标点导航
用法：python3 navigation.py [--goal NAME] [--all] [--list]

架构：
  topic_bridge.py: rabo SDK → /scan, /odom, /tf + /cmd_vel → SDK drive()/spin()
  Nav2: map_server + AMCL + planner + controller + bt_navigator
"""

import json
import os
import sys
import time
import math
import yaml
import subprocess
import argparse

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config

# ─── 参数 ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAP_YAML = os.path.join(BASE_DIR, 'maps', 'map.yaml')
GOALS_FILE = os.path.join(BASE_DIR, 'config', 'goals.yaml')
NAV2_PARAMS = os.path.join(BASE_DIR, 'config', 'nav2_params.yaml')

# 需要清理的进程名
PROCESS_NAMES = [
    'map_server', 'amcl', 'planner_server', 'controller_server',
    'behavior_server', 'bt_navigator', 'lifecycle_manager', 'topic_bridge',
]

processes = []


def cleanup_procs():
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


class NavigationClient(Node):
    """Nav2 NavigateToPose 动作客户端"""

    def __init__(self):
        super().__init__('navigation_client')
        self.action_client = ActionClient(
            self, NavigateToPose, 'navigate_to_pose')
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

    def wait_for_server(self, timeout=30.0):
        return self.action_client.wait_for_server(timeout_sec=timeout)

    def send_goal(self, x, y, yaw, frame_id='map'):
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = frame_id
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.get_logger().info(
            f'发送目标: x={x:.3f}, y={y:.3f}, yaw={math.degrees(yaw):.1f}')

        future = self.action_client.send_goal_async(
            goal_msg, feedback_callback=self.feedback_callback)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.get_logger().error('目标被拒绝')
            return False

        self.get_logger().info('目标已接受，导航中 ...')
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result()

        # 导航结束，发送零速停车
        self.cmd_vel_pub.publish(Twist())

        if result.status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info('导航成功!')
            return True
        else:
            self.get_logger().warn(f'导航结束，状态码: {result.status}')
            return False

    def feedback_callback(self, feedback_msg):
        fb = feedback_msg.feedback
        pos = fb.current_pose.pose.position
        remaining = fb.distance_remaining
        print(f'\r  距目标: {remaining:.2f}m  当前: ({pos.x:.2f}, {pos.y:.2f})  ',
              end='', flush=True)


def load_goals():
    if not os.path.exists(GOALS_FILE):
        print(f'[ERROR] 目标文件不存在: {GOALS_FILE}')
        print('请先运行 set_goals.py 设定目标点')
        return []
    with open(GOALS_FILE, 'r') as f:
        data = yaml.safe_load(f)
        return data.get('goals', []) if data else []


def set_initial_pose():
    """从 /odom 读取当前位姿，发布到 /initialpose 供 AMCL 使用。"""
    try:
        result = subprocess.run(
            ['ros2', 'topic', 'echo', '/odom', '--once'],
            capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return
        # ros2 topic echo 可能输出多个 YAML 文档，只取第一个
        docs = list(yaml.safe_load_all(result.stdout))
        if not docs:
            return
        odom_msg = docs[0]
        pos = odom_msg['pose']['pose']['position']
        ori = odom_msg['pose']['pose']['orientation']
        x, y = pos['x'], pos['y']
        oz, ow = ori['z'], ori['w']
        yaw = math.atan2(2.0 * ow * oz, 1.0 - 2.0 * oz * oz)
        print(f'  机器人位置: ({x:.2f}, {y:.2f}), yaw={math.degrees(yaw):.0f}°')
        pose_msg = json.dumps({
            "header": {"frame_id": "map"},
            "pose": {"pose": {
                "position": {"x": x, "y": y, "z": 0.0},
                "orientation": {"x": 0.0, "y": 0.0, "z": oz, "w": ow}
            }, "covariance": [0.0] * 36}
        })
        for attempt in range(3):
            try:
                subprocess.run([
                    'ros2', 'topic', 'pub', '--once',
                    '/initialpose',
                    'geometry_msgs/msg/PoseWithCovarianceStamped',
                    pose_msg,
                ], capture_output=True, timeout=5)
            except subprocess.TimeoutExpired:
                pass
            time.sleep(1)
        print('  初始位姿已设置')
    except Exception as e:
        print(f'  WARNING: 无法设置初始位姿: {e}')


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

    if not os.path.exists(MAP_YAML):
        print(f'[ERROR] 地图文件不存在: {MAP_YAML}')
        print('请先运行 mapping.py 建图')
        return

    rclpy.init()
    nav_client = None

    try:
        print('============================================')
        print('Nav2 导航')
        print(f'地图: {MAP_YAML}')
        print('============================================')

        # Step 0: 清理残留进程
        print('\n[1/5] 清理残留进程...')
        kill_existing()

        # Step 1: 启动 topic_bridge (含 /cmd_vel 桥接)
        print('[2/5] 启动 Topic Bridge...')
        launch([sys.executable, 'topic_bridge.py'], cwd=BASE_DIR)
        time.sleep(3)

        # Step 2: 启动 Nav2 各节点
        print('[3/5] 启动 Nav2 节点...')
        launch(['ros2', 'run', 'nav2_map_server', 'map_server',
                '--ros-args', '-p', f'yaml_filename:={MAP_YAML}',
                '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_amcl', 'amcl',
                '--ros-args', '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_planner', 'planner_server',
                '--ros-args', '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_controller', 'controller_server',
                '--ros-args', '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_behaviors', 'behavior_server',
                '--ros-args', '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_bt_navigator', 'bt_navigator',
                '--ros-args', '--params-file', NAV2_PARAMS])

        wait_for_node('/map_server')
        wait_for_node('/amcl')
        wait_for_node('/planner_server')
        wait_for_node('/controller_server')
        wait_for_node('/behavior_server')
        wait_for_node('/bt_navigator')

        # Step 3: lifecycle 激活
        print('[4/5] 激活 lifecycle 节点...')
        all_nodes = ['map_server', 'amcl', 'planner_server',
                     'controller_server', 'behavior_server', 'bt_navigator']
        node_names_str = str(all_nodes)
        launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
                '--ros-args',
                '-p', 'autostart:=true',
                '-p', f'node_names:={node_names_str}',
                '-p', 'bond_timeout:=0.0'])

        wait_for_node('/lifecycle_manager')
        time.sleep(5)

        # Step 4: 设置 AMCL 初始位姿
        print('[5/5] 设置初始位姿...')
        set_initial_pose()

        # 等待 NavigateToPose action server
        nav_client = NavigationClient()
        print('[INFO] 等待 NavigateToPose action server...')
        if not nav_client.wait_for_server(timeout=30.0):
            print('[ERROR] Nav2 动作服务器连接超时')
            return
        print('[OK] Nav2 已就绪!\n')

        # 执行导航
        for i, goal in enumerate(nav_goals):
            print(f'{"="*50}')
            print(f'  目标 [{i+1}/{len(nav_goals)}]: {goal["name"]}')
            print(f'  位置: x={goal["x"]:+.3f}  y={goal["y"]:+.3f}  '
                  f'yaw={math.degrees(goal["yaw"]):+.1f}°')
            print(f'{"="*50}')

            success = nav_client.send_goal(goal['x'], goal['y'], goal['yaw'])
            print(f'\n[{"OK" if success else "WARN"}] '
                  f'{"已到达" if success else "未能到达"}: {goal["name"]}')

            if i < len(nav_goals) - 1:
                print('[INFO] 3s 后前往下一目标 ...')
                time.sleep(3)

        print('\n[OK] 所有导航任务完成!')

    except KeyboardInterrupt:
        print('\n[INFO] Ctrl+C 中断')
    finally:
        if nav_client:
            nav_client.destroy_node()
        cleanup_procs()
        rclpy.shutdown()
        print('[OK] 已清理退出')


if __name__ == '__main__':
    main()
