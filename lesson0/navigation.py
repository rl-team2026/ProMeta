#!/usr/bin/env python3
"""
Nav2 导航脚本
功能：topic_bridge + map_server + AMCL + Nav2 全栈 + 目标点导航
用法：python3 navigation.py [--goal NAME] [--all] [--list]

架构：
  topic_bridge.py: rabo SDK → /scan, /odom, /tf + map→odom TF + /cmd_vel → SDK
  Nav2: map_server + planner + controller + bt_navigator (无AMCL, 定位靠odom)
"""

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
from rabo_robocap import GalaxeaR1LiteChassis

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

        # 导航结束，连续发送零速停车确保底盘收到
        for _ in range(5):
            self.cmd_vel_pub.publish(Twist())
            time.sleep(0.1)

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


def get_odom_yaw(ori):
    """从 odom orientation 字典提取 yaw。"""
    return math.atan2(2.0 * ori['w'] * ori['z'], 1.0 - 2.0 * ori['z'] ** 2)


def normalize_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def verify_goal(chassis, goal_x, goal_y, goal_yaw,
                xy_tol=0.05, yaw_tol=math.radians(5), hold_time=2.0, timeout=30.0):
    """用 odom 数据验证机器人是否稳定停在目标姿态 hold_time 秒。"""
    in_tolerance_since = None
    start = time.time()

    while time.time() - start < timeout:
        odom = chassis.get_odom_data()
        if odom is None:
            time.sleep(0.05)
            continue

        x = odom['position']['x']
        y = odom['position']['y']
        yaw = get_odom_yaw(odom['orientation'])

        dx = goal_x - x
        dy = goal_y - y
        dist = math.sqrt(dx * dx + dy * dy)
        yaw_err = abs(normalize_angle(goal_yaw - yaw))

        ok = dist < xy_tol and yaw_err < yaw_tol

        if ok:
            if in_tolerance_since is None:
                in_tolerance_since = time.time()
            held = time.time() - in_tolerance_since
            print(f'\r  [验证] dist={dist:.3f}m yaw_err={math.degrees(yaw_err):.1f}° '
                  f'保持 {held:.1f}/{hold_time:.1f}s  ', end='', flush=True)
            if held >= hold_time:
                print()
                return True
        else:
            in_tolerance_since = None
            print(f'\r  [验证] dist={dist:.3f}m yaw_err={math.degrees(yaw_err):.1f}° '
                  f'未达标  ', end='', flush=True)

        time.sleep(0.05)

    print()
    return False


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

    if not os.path.exists(MAP_YAML):
        print(f'[ERROR] 地图文件不存在: {MAP_YAML}')
        print('请先运行 mapping.py 建图')
        return

    rclpy.init()
    nav_client = None
    chassis = None

    try:
        print('============================================')
        print('Nav2 导航')
        print(f'地图: {MAP_YAML}')
        print('============================================')

        # Step 0: 清理残留进程
        print('\n[1/4] 清理残留进程...')
        kill_existing()

        # Step 1: 启动 topic_bridge (odom定位 + /cmd_vel桥接 + map→odom TF)
        print('[2/4] 启动 Topic Bridge...')
        launch([sys.executable, 'topic_bridge.py'], cwd=BASE_DIR)
        time.sleep(3)

        # 创建底盘实例用于 odom 读取和验证
        chassis = GalaxeaR1LiteChassis(
            robot_id=Config.CHASSIS_ROBOT_ID, mode=Config.CHASSIS_MODE)

        # Step 2: 启动 Nav2 各节点 (无 AMCL，定位由 topic_bridge 的 odom 提供)
        print('[3/4] 启动 Nav2 节点...')
        launch(['ros2', 'run', 'nav2_map_server', 'map_server',
                '--ros-args', '-p', f'yaml_filename:={MAP_YAML}',
                '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_planner', 'planner_server',
                '--ros-args', '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_controller', 'controller_server',
                '--ros-args', '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_behaviors', 'behavior_server',
                '--ros-args', '--params-file', NAV2_PARAMS])
        launch(['ros2', 'run', 'nav2_bt_navigator', 'bt_navigator',
                '--ros-args', '--params-file', NAV2_PARAMS])

        wait_for_node('/map_server')
        wait_for_node('/planner_server')
        wait_for_node('/controller_server')
        wait_for_node('/behavior_server')
        wait_for_node('/bt_navigator')

        # Step 3: lifecycle 激活
        print('[4/4] 激活 lifecycle 节点...')
        all_nodes = ['map_server', 'planner_server',
                     'controller_server', 'behavior_server', 'bt_navigator']
        node_names_str = str(all_nodes)
        launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
                '--ros-args',
                '-p', 'autostart:=true',
                '-p', f'node_names:={node_names_str}',
                '-p', 'bond_timeout:=0.0'])

        wait_for_node('/lifecycle_manager')
        time.sleep(5)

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

            nav_client.send_goal(goal['x'], goal['y'], goal['yaw'])

            # 用 odom 验证：在目标姿态停留 2s 才算成功
            print(f'\n  Nav2 完成，开始 odom 验证...')
            success = verify_goal(chassis, goal['x'], goal['y'], goal['yaw'])
            print(f'[{"OK" if success else "WARN"}] '
                  f'{"已到达" if success else "未能到达"}: {goal["name"]}')

            if i < len(nav_goals) - 1:
                print('[INFO] 3s 后前往下一目标 ...')
                time.sleep(3)

        print('\n[OK] 所有导航任务完成!')

    except KeyboardInterrupt:
        print('\n[INFO] Ctrl+C 中断')
    finally:
        # 等待底盘完全停止后再清理
        time.sleep(1)
        if chassis:
            chassis.stop()
            time.sleep(0.3)
            chassis.shutdown()
        if nav_client:
            nav_client.destroy_node()
        cleanup_procs()
        rclpy.shutdown()
        print('[OK] 已清理退出')


if __name__ == '__main__':
    main()
