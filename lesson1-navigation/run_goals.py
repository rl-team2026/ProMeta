#!/usr/bin/env python3
"""
run_goals.py - 离散导航：转向→直行→转向
============================================================================

不使用 Nav2 controller_server，直接通过底盘 SDK 执行离散动作：
  1. 原地转向，对准目标点
  2. 直行到目标点附近
  3. 原地转到目标朝向

适用于只能 drive(直行) 和 spin(原地自转) 的底盘。

使用:
  python3 run_goals.py

前置条件:
  run_navigation.py 已在另一个终端运行且就绪（提供 /odom 和底盘 SDK）。

修改 GOALS 列表即可自定义目标序列，每个元素为 (x, y, yaw)。
============================================================================
"""

import math
import sys
import os
import time

# 导入项目配置和底盘 SDK
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis

# ============================================================================
# 目标位置列表: (x, y, yaw)
# ============================================================================
GOALS = [
    (2.5, -4.0, 0.0),
    (3.2, -4.0, 0.0),
]

# ============================================================================
# 导航参数
# ============================================================================
DRIVE_SPEED = 0.075           # 直行速度 (m/s)
SPIN_SPEED = 0.1              # 自转速度 (rad/s)
XY_TOLERANCE = 0.05           # 到达目标的距离容差 (m)
YAW_TOLERANCE = 0.035         # 航向容差 (rad, ~2°)
ODOM_POLL_RATE = 0.05         # 里程计轮询间隔 (s)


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


class DiscreteNavigator:
    """离散导航器：转向→直行→转向。"""

    def __init__(self):
        self.chassis = GalaxeaR1LiteChassis(
            robot_id=Config.CHASSIS_ROBOT_ID,
            mode=Config.CHASSIS_MODE,
        )
        print(f'Chassis SDK initialized')

    def get_pose(self):
        """获取当前位置和航向。"""
        odom = self.chassis.get_odom_data()
        if odom is None:
            return None, None, None
        x = odom['position']['x']
        y = odom['position']['y']
        yaw = get_yaw(odom['orientation'])
        return x, y, yaw

    def spin_to(self, target_yaw):
        """原地转到目标航向。接近目标时减速提升精度。"""
        while True:
            x, y, yaw = self.get_pose()
            if yaw is None:
                time.sleep(ODOM_POLL_RATE)
                continue

            error = normalize_angle(target_yaw - yaw)
            if abs(error) < YAW_TOLERANCE:
                self.chassis.stop()
                return

            # 比例减速：误差小时降速，最低 0.03 rad/s
            speed = max(0.03, min(SPIN_SPEED, abs(error) * 0.5))
            speed = speed if error > 0 else -speed
            self.chassis.spin(speed)
            time.sleep(ODOM_POLL_RATE)

    def drive_to(self, target_x, target_y):
        """直行到目标点。接近时减速，中途航向偏差过大自动修正。"""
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

            # 检查是否需要中途修正航向
            heading_to_goal = math.atan2(dy, dx)
            heading_error = abs(normalize_angle(heading_to_goal - yaw))
            if heading_error > 0.15:  # ~8.6°，航向偏差较小就修正，提升精度
                self.chassis.stop()
                print(f'    heading correction (error={math.degrees(heading_error):.0f}°)')
                self.spin_to(heading_to_goal)

            # 比例减速：接近目标时降速，最低 0.02 m/s
            speed = max(0.02, min(DRIVE_SPEED, dist * 0.3))
            self.chassis.drive(speed)
            time.sleep(ODOM_POLL_RATE)

    def navigate_to(self, goal_x, goal_y, goal_yaw):
        """完整导航到目标点：转向→直行→转向。"""
        x, y, yaw = self.get_pose()
        if x is None:
            print('  ERROR: cannot read odom')
            return False

        dist = math.sqrt((goal_x - x) ** 2 + (goal_y - y) ** 2)
        heading = math.atan2(goal_y - y, goal_x - x)

        print(f'  Current: ({x:.2f}, {y:.2f}), yaw={math.degrees(yaw):.0f}°')
        print(f'  Target:  ({goal_x:.2f}, {goal_y:.2f}), yaw={math.degrees(goal_yaw):.0f}°')
        print(f'  Distance: {dist:.2f}m, heading: {math.degrees(heading):.0f}°')

        # Step 1: 转向 — 面朝目标点
        print(f'  [1/3] Spinning to face goal...')
        self.spin_to(heading)

        # Step 2: 直行 — 走到目标点
        print(f'  [2/3] Driving to goal...')
        self.drive_to(goal_x, goal_y)

        # Step 3: 转向 — 调整到目标朝向
        print(f'  [3/3] Spinning to goal yaw...')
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


if __name__ == '__main__':
    main()
