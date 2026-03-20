#!/usr/bin/env python3
"""
run_goals.py - 依次发送多个导航目标
============================================================================

使用:
  python3 run_goals.py

前置条件:
  run_navigation.py 已在另一个终端运行且就绪。

修改 GOALS 列表即可自定义目标序列，每个元素为 (x, y, yaw) :
  x, y  — 地图坐标 (米)
  yaw   — 到达后朝向 (弧度), 0 = 朝 x 正方向
============================================================================
"""

import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

# ============================================================================
# 目标位置列表: (x, y, yaw)
# ============================================================================
GOALS = [
    (2.5, -4.0, 0.0),
    (3.2, -4.0, 0.0),

]


def create_pose(navigator, x, y, yaw):
    """构造 PoseStamped 消息。"""
    pose = PoseStamped()
    pose.header.frame_id = 'map'
    pose.header.stamp = navigator.get_clock().now().to_msg()
    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)
    pose.pose.orientation.z = math.sin(yaw / 2.0)
    pose.pose.orientation.w = math.cos(yaw / 2.0)
    return pose


def get_current_odom(navigator, timeout=10.0):
    """从 /odom 话题获取机器人当前位置。"""
    odom_msg = None

    def odom_cb(msg):
        nonlocal odom_msg
        odom_msg = msg

    sub = navigator.create_subscription(Odometry, '/odom', odom_cb, 10)
    start = time.time()
    while odom_msg is None and (time.time() - start) < timeout:
        rclpy.spin_once(navigator, timeout_sec=0.5)
    navigator.destroy_subscription(sub)
    return odom_msg


def set_initial_pose_from_odom(navigator):
    """用当前 odom 位置设置 AMCL 初始位姿。"""
    print('Reading current odom position...')
    odom = get_current_odom(navigator)
    if odom is None:
        print('WARNING: Could not read /odom, skipping initial pose.')
        return

    x = odom.pose.pose.position.x
    y = odom.pose.pose.position.y
    oz = odom.pose.pose.orientation.z
    ow = odom.pose.pose.orientation.w
    print(f'  Odom position: ({x:.2f}, {y:.2f})')

    init_pose = PoseStamped()
    init_pose.header.frame_id = 'map'
    init_pose.header.stamp = navigator.get_clock().now().to_msg()
    init_pose.pose.position.x = x
    init_pose.pose.position.y = y
    init_pose.pose.orientation.z = oz
    init_pose.pose.orientation.w = ow
    navigator.setInitialPose(init_pose)
    # 等待 AMCL 收敛
    time.sleep(3)


def main():
    rclpy.init()
    navigator = BasicNavigator()

    # 持续订阅 /odom 用于诊断对比
    latest_odom = [None]
    def _odom_cb(msg):
        latest_odom[0] = msg
    odom_sub = navigator.create_subscription(Odometry, '/odom', _odom_cb, 10)

    # 用当前 odom 位置设置 AMCL 初始位姿
    set_initial_pose_from_odom(navigator)

    # 等待 Nav2 完全就绪 (AMCL 定位完成、costmap 加载地图、所有节点 active)
    print('Waiting for Nav2 to be fully active...')
    navigator.waitUntilNav2Active()
    print('Nav2 is ready!\n')

    for i, (x, y, yaw) in enumerate(GOALS):
        print(f'[{i + 1}/{len(GOALS)}] Navigating to ({x}, {y}, yaw={yaw:.2f}) ...')

        goal_pose = create_pose(navigator, x, y, yaw)
        navigator.goToPose(goal_pose)

        while not navigator.isTaskComplete():
            feedback = navigator.getFeedback()
            if feedback:
                fp = feedback.current_pose.pose.position
                dist = feedback.distance_remaining
                # 同时打印 odom 位置对比
                odom_str = '?'
                if latest_odom[0]:
                    op = latest_odom[0].pose.pose.position
                    odom_str = f'({op.x:.2f}, {op.y:.2f})'
                print(f'  Nav2=({fp.x:.2f}, {fp.y:.2f})  '
                      f'Odom={odom_str}  '
                      f'remaining={dist:.2f}m')
            time.sleep(2)

        result = navigator.getResult()
        if result == TaskResult.SUCCEEDED:
            print(f'  Goal {i + 1} succeeded!\n')
        elif result == TaskResult.CANCELED:
            print(f'  Goal {i + 1} was canceled.\n')
        elif result == TaskResult.FAILED:
            print(f'  Goal {i + 1} failed.\n')

    navigator.destroy_subscription(odom_sub)
    print('All goals finished!')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
