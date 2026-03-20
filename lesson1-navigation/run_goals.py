#!/usr/bin/env python3
"""
run_goals.py - 离散导航 + 全局路径规划避障
============================================================================

流程：
  1. 调用 Nav2 planner_server 规划全局路径（避开障碍物）
  2. 从路径中采样航点（每隔 WAYPOINT_SPACING 米取一个点）
  3. 对每个航点执行离散动作：转向→直行
  4. 最后一个航点到达后，调整到目标朝向

使用:
  python3 run_goals.py

前置条件:
  run_navigation.py 已在另一个终端运行且就绪。
============================================================================
"""

import math
import sys
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import ComputePathToPose
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

# 导入项目配置和底盘 SDK
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis

# ============================================================================
# 目标位置列表: (x, y, yaw)
# ============================================================================
GOALS = [
    (2.0, -4.0, 0.0),
    (2.25, -3.08, 0.0),
]

# ============================================================================
# 导航参数
# ============================================================================
DRIVE_SPEED = 0.075           # 直行速度 (m/s)
SPIN_SPEED = 0.1              # 自转速度 (rad/s)
XY_TOLERANCE = 0.05           # 到达目标的距离容差 (m)
YAW_TOLERANCE = 0.035         # 航向容差 (rad, ~2°)
ODOM_POLL_RATE = 0.05         # 里程计轮询间隔 (s)
WAYPOINT_SPACING = 0.5        # 路径采样间距 (m)


def normalize_angle(angle):
    """将角度归一化到 [-pi, pi]。"""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def get_yaw(orientation):
    """从四元数提取 yaw 角。"""
    oz, ow = orientation['z'], orientation['w']
    return math.atan2(2.0 * ow * oz, 1.0 - 2.0 * oz * oz)


def sample_waypoints(path_poses, spacing):
    """从全局路径中按间距采样航点，始终包含终点。"""
    if not path_poses:
        return []

    waypoints = []
    accumulated = 0.0
    prev = path_poses[0]

    for pose in path_poses[1:]:
        dx = pose.pose.position.x - prev.pose.position.x
        dy = pose.pose.position.y - prev.pose.position.y
        dist = math.sqrt(dx * dx + dy * dy)
        accumulated += dist
        if accumulated >= spacing:
            waypoints.append((pose.pose.position.x, pose.pose.position.y))
            accumulated = 0.0
        prev = pose

    # 始终包含终点
    last = path_poses[-1]
    end = (last.pose.position.x, last.pose.position.y)
    if not waypoints or waypoints[-1] != end:
        waypoints.append(end)

    return waypoints


class DiscreteNavigator(Node):
    """离散导航器：全局路径规划 + 转向→直行执行。"""

    def __init__(self):
        super().__init__('discrete_navigator')

        # 底盘 SDK
        self.chassis = GalaxeaR1LiteChassis(
            robot_id=Config.CHASSIS_ROBOT_ID,
            mode=Config.CHASSIS_MODE,
        )
        self.get_logger().info('Chassis SDK initialized')

        # 路径规划 action client
        self._plan_client = ActionClient(
            self, ComputePathToPose, 'compute_path_to_pose')

        # 实时位置打印计时
        self._last_print_time = 0.0

    def get_pose(self):
        """获取当前位置和航向。"""
        odom = self.chassis.get_odom_data()
        if odom is None:
            return None, None, None
        x = odom['position']['x']
        y = odom['position']['y']
        yaw = get_yaw(odom['orientation'])
        return x, y, yaw

    def compute_path(self, goal_x, goal_y):
        """调用 Nav2 planner_server 规划全局路径。"""
        if not self._plan_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn('Planner server not available, using direct path')
            return None

        x, y, yaw = self.get_pose()
        if x is None:
            return None

        # 构建请求
        goal_msg = ComputePathToPose.Goal()
        goal_msg.start.header.frame_id = 'map'
        goal_msg.start.pose.position.x = x
        goal_msg.start.pose.position.y = y
        goal_msg.start.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.start.pose.orientation.w = math.cos(yaw / 2.0)

        goal_msg.goal.header.frame_id = 'map'
        goal_msg.goal.pose.position.x = goal_x
        goal_msg.goal.pose.position.y = goal_y
        goal_msg.goal.pose.orientation.w = 1.0

        goal_msg.use_start = True

        # 发送并等待结果
        future = self._plan_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            self.get_logger().warn('Path planning rejected')
            return None

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=10.0)
        result = result_future.result()
        if result is None:
            self.get_logger().warn('Path planning failed')
            return None

        return result.result.path.poses

    def _print_status(self, x, y, yaw, action):
        """每1秒打印一次实时位置。"""
        now = time.time()
        if now - self._last_print_time >= 1.0:
            print(f'    [{action}] pos=({x:.3f}, {y:.3f}) yaw={math.degrees(yaw):.1f}°')
            self._last_print_time = now

    def spin_to(self, target_yaw):
        """原地转到目标航向。接近目标时减速。"""
        while True:
            x, y, yaw = self.get_pose()
            if yaw is None:
                time.sleep(ODOM_POLL_RATE)
                continue

            error = normalize_angle(target_yaw - yaw)
            if abs(error) < YAW_TOLERANCE:
                self.chassis.stop()
                return

            self._print_status(x, y, yaw, f'spin err={math.degrees(error):.1f}°')

            speed = max(0.03, min(SPIN_SPEED, abs(error) * 0.5))
            speed = speed if error > 0 else -speed
            self.chassis.spin(speed)
            time.sleep(ODOM_POLL_RATE)

    def drive_to(self, target_x, target_y):
        """直行到目标点。接近时减速，航向偏差过大自动修正。"""
        while True:
            x, y, yaw = self.get_pose()
            if x is None:
                time.sleep(ODOM_POLL_RATE)
                continue

            dx = target_x - x
            dy = target_y - y
            dist = math.sqrt(dx * dx + dy * dy)

            if dist < XY_TOLERANCE:
                self.chassis.stop()
                return

            self._print_status(x, y, yaw, f'drive dist={dist:.2f}m')

            heading_to_goal = math.atan2(dy, dx)
            heading_error = abs(normalize_angle(heading_to_goal - yaw))
            if heading_error > 0.15:
                self.chassis.stop()
                print(f'    heading correction (error={math.degrees(heading_error):.0f}°)')
                self.spin_to(heading_to_goal)

            speed = max(0.02, min(DRIVE_SPEED, dist * 0.3))
            self.chassis.drive(speed)
            time.sleep(ODOM_POLL_RATE)

    def navigate_to(self, goal_x, goal_y, goal_yaw):
        """完整导航：规划路径→沿路径点离散执行→调整朝向。"""
        x, y, yaw = self.get_pose()
        if x is None:
            print('  ERROR: cannot read odom')
            return False

        dist = math.sqrt((goal_x - x) ** 2 + (goal_y - y) ** 2)
        print(f'  Current: ({x:.2f}, {y:.2f}), yaw={math.degrees(yaw):.0f}°')
        print(f'  Target:  ({goal_x:.2f}, {goal_y:.2f}), yaw={math.degrees(goal_yaw):.0f}°')
        print(f'  Distance: {dist:.2f}m')

        # Step 1: 全局路径规划
        print(f'  [1] Planning path...')
        path_poses = self.compute_path(goal_x, goal_y)

        if path_poses and len(path_poses) > 1:
            waypoints = sample_waypoints(path_poses, WAYPOINT_SPACING)
            print(f'      Path: {len(path_poses)} poses -> {len(waypoints)} waypoints')
        else:
            # 规划失败，直接走直线
            print(f'      No path, using direct line')
            waypoints = [(goal_x, goal_y)]

        # Step 2: 沿航点离散执行
        for i, (wx, wy) in enumerate(waypoints):
            cx, cy, cyaw = self.get_pose()
            if cx is None:
                continue
            heading = math.atan2(wy - cy, wx - cx)
            wdist = math.sqrt((wx - cx) ** 2 + (wy - cy) ** 2)
            print(f'  [2] Waypoint {i+1}/{len(waypoints)}: '
                  f'({wx:.2f}, {wy:.2f}), dist={wdist:.2f}m')

            # 转向面朝航点
            self.spin_to(heading)
            # 直行到航点
            self.drive_to(wx, wy)

        # Step 3: 调整到目标朝向
        print(f'  [3] Final yaw adjustment...')
        self.spin_to(goal_yaw)

        # 打印最终位置
        fx, fy, fyaw = self.get_pose()
        if fx is not None:
            error = math.sqrt((goal_x - fx) ** 2 + (goal_y - fy) ** 2)
            print(f'  Arrived: ({fx:.2f}, {fy:.2f}), yaw={math.degrees(fyaw):.0f}°, error={error:.2f}m')

        return True

    def stop(self):
        try:
            self.chassis.stop()
        except Exception:
            pass


def main():
    rclpy.init()
    nav = DiscreteNavigator()

    try:
        for i, (x, y, yaw) in enumerate(GOALS):
            print(f'\n[{i + 1}/{len(GOALS)}] Navigating to ({x}, {y}, yaw={math.degrees(yaw):.0f}°)')
            success = nav.navigate_to(x, y, yaw)
            if success:
                print(f'  Goal {i + 1} done!\n')
            else:
                print(f'  Goal {i + 1} failed!\n')
            time.sleep(1)

        print('All goals finished!')
    except KeyboardInterrupt:
        print('\nInterrupted.')
    finally:
        nav.stop()
        nav.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
