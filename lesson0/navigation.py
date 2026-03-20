#!/usr/bin/env python3
"""
Nav2 导航脚本
功能：加载地图 + cmd_vel桥接(仅雷达) + 目标点导航
用法：python3 navigation.py [--goal NAME] [--all] [--list]

架构：
  ros_gz_bridge: Gazebo lidar → /scan
  nav2: /scan + /odom + /tf → 规划 → /cmd_vel
  CmdVelBridge: /cmd_vel → SDK drive()/spin()
  odom/tf: SDK 内部处理
"""

import os
import sys
import time
import math
import yaml
import subprocess
import threading
import argparse

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import Twist, PoseStamped
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis

# ─── 参数 ───
ROBOT_ID = Config.CHASSIS_ROBOT_ID
SCENE_ID = os.environ.get('RDTP_USER_SCENE', None)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAP_YAML = os.path.join(BASE_DIR, 'maps', 'cafe_map.yaml')
GOALS_FILE = os.path.join(BASE_DIR, 'config', 'goals.yaml')
NAV2_PARAMS = os.path.join(BASE_DIR, 'config', 'nav2_params.yaml')

GZ_LIDAR_TOPIC = Config.LASER_SCAN_TOPIC
ROS_SCAN_TOPIC = '/scan'

# cmd_vel 桥接阈值（来自 Config）
ANGULAR_THRESHOLD = Config.ANGULAR_PRIORITY_THRESHOLD
LINEAR_THRESHOLD = Config.LINEAR_MIN_THRESHOLD


class CmdVelBridge(Node):
    """
    订阅 /cmd_vel → SDK drive()/spin()
    底盘不能同时直行和旋转，优先旋转
    """

    def __init__(self, chassis):
        super().__init__('cmd_vel_bridge')
        self.chassis = chassis
        self.current_mode = 'stop'

        self.sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10)
        self.get_logger().info('CmdVel 桥接已启动')

        self.last_cmd_time = time.time()
        self.timer = self.create_timer(0.5, self.watchdog)

    def cmd_vel_callback(self, msg: Twist):
        self.last_cmd_time = time.time()
        angular_z = msg.angular.z
        linear_x = msg.linear.x

        if abs(angular_z) > ANGULAR_THRESHOLD:
            self.chassis.spin(angular_z)
            self.current_mode = 'spin'
        elif abs(linear_x) > LINEAR_THRESHOLD:
            self.chassis.drive(linear_x)
            self.current_mode = 'drive'
        else:
            if self.current_mode != 'stop':
                self.chassis.stop()
                self.current_mode = 'stop'

    def watchdog(self):
        if time.time() - self.last_cmd_time > 2.0 and self.current_mode != 'stop':
            self.get_logger().warn('cmd_vel 超时，自动停止')
            self.chassis.stop()
            self.current_mode = 'stop'


class NavigationClient(Node):
    """Nav2 NavigateToPose 动作客户端"""

    def __init__(self):
        super().__init__('navigation_client')
        self.action_client = ActionClient(
            self, NavigateToPose, 'navigate_to_pose')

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


def launch_gz_lidar_bridge():
    """只桥接雷达，odom/tf 由 SDK 处理"""
    cmd = [
        'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
        f'{GZ_LIDAR_TOPIC}@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
        '--ros-args', '-r', f'{GZ_LIDAR_TOPIC}:={ROS_SCAN_TOPIC}',
    ]
    print(f'[INFO] 桥接雷达: {GZ_LIDAR_TOPIC} -> {ROS_SCAN_TOPIC}')
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def launch_nav2():
    if not os.path.exists(MAP_YAML):
        print(f'[ERROR] 地图文件不存在: {MAP_YAML}')
        print('请先运行 mapping.py 建图')
        return None
    cmd = [
        'ros2', 'launch', 'nav2_bringup', 'bringup_launch.py',
        f'map:={MAP_YAML}',
        f'params_file:={NAV2_PARAMS}',
        'use_sim_time:=true',
    ]
    print('[INFO] 启动 Nav2 (bringup: 定位 + 导航) ...')
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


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

    rclpy.init()
    chassis = None
    procs = []
    bridge_node = None
    nav_client = None

    try:
        print('[INFO] 连接机器人 ...')
        chassis = GalaxeaR1LiteChassis(robot_id=ROBOT_ID, mode='sim',
                                        scene_id=SCENE_ID)
        print('[OK] 机器人已连接')

        # cmd_vel 桥接
        bridge_node = CmdVelBridge(chassis)
        bridge_thread = threading.Thread(
            target=lambda: rclpy.spin(bridge_node), daemon=True)
        bridge_thread.start()

        # 只桥接雷达
        procs.append(launch_gz_lidar_bridge())
        time.sleep(2)

        # 启动 nav2
        nav2_proc = launch_nav2()
        if not nav2_proc:
            return
        procs.append(nav2_proc)
        print('[INFO] 等待 Nav2 初始化 (~10s) ...')
        time.sleep(10)

        nav_client = NavigationClient()
        if not nav_client.wait_for_server(timeout=30.0):
            print('[ERROR] Nav2 动作服务器连接超时')
            return
        print('[OK] Nav2 已就绪')

        # 执行导航
        for i, goal in enumerate(nav_goals):
            print(f'\n{"="*50}')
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
        if chassis:
            chassis.stop()
            time.sleep(0.3)
            chassis.shutdown()
        if bridge_node:
            bridge_node.destroy_node()
        if nav_client:
            nav_client.destroy_node()
        for p in procs:
            p.terminate()
            p.wait(timeout=5)
        rclpy.shutdown()
        print('[OK] 已清理退出')


if __name__ == '__main__':
    main()
