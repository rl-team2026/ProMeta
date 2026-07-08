#!/usr/bin/env python3
"""
navigator.py - 导航能力封装
============================================================================

使用:
    from navigator import Navigator

    nav = Navigator(
        robot_id='re999...',
        laser_topic='/gs_.../tp_lid_...',
        map_path='/path/to/map.yaml',
    )
    success = nav.nav_to(2.55, -3.0, 3.14)
    nav.shutdown()
============================================================================
"""

import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_NAV2_PARAMS = os.path.join(_BASE_DIR, 'config', 'nav2_params.yaml')


@dataclass
class NavigationResult:
    """导航结果记录（用于数据采集）。"""
    success: bool
    distance: float = 0.0
    duration: float = 0.0
    start_x: float = 0.0
    start_y: float = 0.0
    start_yaw: float = 0.0
    end_x: float = 0.0
    end_y: float = 0.0
    end_yaw: float = 0.0


_PROCESS_NAMES = [
    'map_server', 'amcl', 'planner_server', 'controller_server',
    'behavior_server', 'bt_navigator', 'lifecycle_manager', 'topic_bridge',
]

# 微调参数
_XY_TOL = 0.05
_YAW_TOL = math.radians(2)
_SPIN_SPEED = 0.4
_DRIVE_SPEED = 0.075
_POLL_RATE = 0.05


def _normalize_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class _NavNode(Node):
    """内部 ROS2 节点：NavigateToPose 客户端 + odom 订阅 + cmd_vel 发布"""

    def __init__(self):
        super().__init__('navigator_node')
        self.action_client = ActionClient(
            self, NavigateToPose, 'navigate_to_pose')
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.cmd_vel_direct_pub = self.create_publisher(Twist, '/cmd_vel_direct', 10)
        self._odom_data = None
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)

    def _odom_cb(self, msg):
        self._odom_data = msg

    def get_pose(self):
        msg = self._odom_data
        if msg is None:
            return None, None, None
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * ori.w * ori.z, 1.0 - 2.0 * ori.z ** 2)
        return pos.x, pos.y, yaw

    def send_cmd_vel(self, linear_x=0.0, angular_z=0.0):
        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        self.cmd_vel_pub.publish(msg)

    def send_direct(self, linear_x=0.0, angular_z=0.0):
        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        self.cmd_vel_direct_pub.publish(msg)

    def stop(self):
        for _ in range(5):
            self.send_direct()
            time.sleep(0.1)


class Navigator:
    """
    导航封装类。实例化后自动启动 topic_bridge + Nav2 全栈。

    使用:
        nav = Navigator(robot_id='...', laser_topic='...', map_path='...')
        success = nav.nav_to(x, y, yaw)
        nav.shutdown()
    """

    def __init__(self, robot_id, laser_topic, map_path,
                 nav2_params=None, mode='sim'):
        self._processes = []
        self._node = None
        self._rclpy_inited = False

        if nav2_params is None:
            nav2_params = _DEFAULT_NAV2_PARAMS

        if not os.path.exists(map_path):
            raise FileNotFoundError(f'地图文件不存在: {map_path}')

        print('[Navigator] 初始化中...')

        # 1. 清理残留进程
        self._kill_existing()

        # 2. 启动 topic_bridge
        print('[Navigator] 启动 Topic Bridge...')
        tb_proc = self._launch([
            sys.executable, os.path.join(_BASE_DIR, 'topic_bridge.py'),
            '--robot-id', robot_id,
            '--laser-topic', laser_topic,
            '--mode', mode,
        ])
        time.sleep(5)
        if tb_proc.poll() is not None:
            raise RuntimeError('topic_bridge 启动失败，请检查仿真环境')

        # 2.5 等待 TF 发布稳定 (topic_bridge 需要时间连接底盘)
        print('[Navigator] 等待 TF 发布稳定...')
        time.sleep(8)

        # 3. 初始化 ROS2（如果外部已调用则跳过）
        if not rclpy.ok():
            rclpy.init()
            self._rclpy_inited = True

        # 4. 启动 Nav2 节点
        print('[Navigator] 启动 Nav2 节点...')
        self._launch(['ros2', 'run', 'nav2_map_server', 'map_server',
                       '--ros-args', '-p', f'yaml_filename:={map_path}',
                       '--params-file', nav2_params])
        self._launch(['ros2', 'run', 'nav2_planner', 'planner_server',
                       '--ros-args', '--params-file', nav2_params])
        self._launch(['ros2', 'run', 'nav2_controller', 'controller_server',
                       '--ros-args', '--params-file', nav2_params])
        self._launch(['ros2', 'run', 'nav2_behaviors', 'behavior_server',
                       '--ros-args', '--params-file', nav2_params])
        self._launch(['ros2', 'run', 'nav2_bt_navigator', 'bt_navigator',
                       '--ros-args', '--params-file', nav2_params])

        self._wait_for_node('/map_server')
        self._wait_for_node('/planner_server')
        self._wait_for_node('/controller_server')
        self._wait_for_node('/behavior_server')
        self._wait_for_node('/bt_navigator')

        # 5. lifecycle 激活
        print('[Navigator] 激活 lifecycle...')
        all_nodes = ['map_server', 'planner_server',
                     'controller_server', 'behavior_server', 'bt_navigator']
        self._launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
                       '--ros-args',
                       '-p', 'autostart:=true',
                       '-p', f'node_names:={str(all_nodes)}',
                       '-p', 'bond_timeout:=0.0'])
        self._wait_for_node('/lifecycle_manager')
        time.sleep(10)  # 等待 lifecycle 激活完成 + TF 稳定

        # 6. 创建导航节点 + spin 线程
        self._node = _NavNode()
        self._spin_thread = threading.Thread(
            target=lambda: rclpy.spin(self._node), daemon=True)
        self._spin_thread.start()

        print('[Navigator] 等待 NavigateToPose action server...')
        if not self._node.action_client.wait_for_server(timeout_sec=30.0):
            raise RuntimeError('Nav2 action server 连接超时')

        print('[Navigator] 就绪!')

    def nav_to(self, x, y, yaw, hold_time=2.0):
        x, y, yaw = float(x), float(y), float(yaw)
        print(f'[Navigator] 导航到 ({x:.3f}, {y:.3f}, yaw={math.degrees(yaw):.1f}°)')

        start_time = time.time()
        start_x, start_y, start_yaw = self.get_pose()
        if start_x is None:
            start_x, start_y, start_yaw = 0.0, 0.0, 0.0

        self._send_nav2_goal(x, y, yaw)
        success = self._fine_tune(x, y, yaw, hold_time)

        duration = time.time() - start_time
        end_x, end_y, end_yaw = self.get_pose()
        if end_x is None:
            end_x, end_y, end_yaw = x, y, yaw
        distance = math.sqrt((x - start_x) ** 2 + (y - start_y) ** 2)
        self._last_nav_result = NavigationResult(
            success=success, distance=distance, duration=duration,
            start_x=start_x, start_y=start_y, start_yaw=start_yaw,
            end_x=end_x, end_y=end_y, end_yaw=end_yaw,
        )
        return success

    def get_last_nav_result(self):
        """获取最近一次导航结果（NavigationResult）。"""
        return getattr(self, '_last_nav_result', None)

    def estimate_nav_cost(self, x, y, yaw=0.0):
        """估算导航代价（不实际导航），基于欧氏距离+朝向差。"""
        cur_x, cur_y, cur_yaw = self.get_pose()
        if cur_x is None:
            return float('inf')
        dist = math.sqrt((x - cur_x) ** 2 + (y - cur_y) ** 2)
        yaw_diff = abs(_normalize_angle(yaw - cur_yaw))
        return dist + 0.5 * yaw_diff

    def get_pose(self):
        """返回 (x, y, yaw) 或 (None, None, None)"""
        if self._node is None:
            return None, None, None
        return self._node.get_pose()

    def shutdown(self):
        """停车 + 清理所有子进程"""
        print('[Navigator] 关闭中...')
        time.sleep(1)
        if self._node:
            self._node.stop()
            self._node.destroy_node()
            self._node = None
        self._cleanup_procs()
        if self._rclpy_inited:
            try:
                rclpy.shutdown()
            except Exception:
                pass
            self._rclpy_inited = False
        print('[Navigator] 已关闭')

    # ─── 私有方法 ───

    def _kill_existing(self):
        for name in _PROCESS_NAMES:
            subprocess.run(['pkill', '-f', name], capture_output=True)
        subprocess.run(['ros2', 'daemon', 'stop'], capture_output=True)
        time.sleep(2)
        subprocess.run(['ros2', 'daemon', 'start'], capture_output=True)

    def _launch(self, cmd, **kwargs):
        p = subprocess.Popen(cmd, **kwargs)
        self._processes.append(p)
        return p

    def _wait_for_node(self, node_name, timeout=30):
        for _ in range(timeout):
            r = subprocess.run(['ros2', 'node', 'list'],
                               capture_output=True, text=True)
            if node_name in r.stdout:
                return True
            time.sleep(1)
        print(f'  WARNING: {node_name} not found after {timeout}s')
        return False

    def _cleanup_procs(self):
        for p in reversed(self._processes):
            try:
                p.terminate()
            except Exception:
                pass
        for p in self._processes:
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
        self._processes.clear()

    def _send_nav2_goal(self, x, y, yaw):
        node = self._node
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = node.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        future = node.action_client.send_goal_async(
            goal_msg, feedback_callback=self._feedback_cb)
        while not future.done():
            time.sleep(0.05)
        goal_handle = future.result()

        if not goal_handle.accepted:
            print('  [Nav2] 目标被拒绝')
            return False

        print('  [Nav2] 导航中...')
        result_future = goal_handle.get_result_async()
        while not result_future.done():
            time.sleep(0.1)

        node.stop()
        result = result_future.result()
        ok = result.status == GoalStatus.STATUS_SUCCEEDED
        print(f'\n  [Nav2] {"完成" if ok else "未完成"}')
        return ok

    def _feedback_cb(self, feedback_msg):
        now = time.time()
        if now - getattr(self, '_last_fb_time', 0) < 2.0:
            return
        self._last_fb_time = now
        fb = feedback_msg.feedback
        pos = fb.current_pose.pose.position
        remaining = fb.distance_remaining
        print(f'  距目标: {remaining:.2f}m  当前: ({pos.x:.2f}, {pos.y:.2f})')

    def _spin_to(self, target_yaw):
        node = self._node
        while True:
            x, y, yaw = node.get_pose()
            if yaw is None:
                time.sleep(_POLL_RATE)
                continue
            err = _normalize_angle(target_yaw - yaw)
            if abs(err) < _YAW_TOL:
                node.send_direct()
                return
            speed = max(0.03, min(_SPIN_SPEED, abs(err) * 0.5))
            node.send_direct(angular_z=speed if err > 0 else -speed)
            time.sleep(_POLL_RATE)

    def _drive_to(self, tx, ty):
        node = self._node
        while True:
            x, y, yaw = node.get_pose()
            if x is None:
                time.sleep(_POLL_RATE)
                continue
            dx, dy = tx - x, ty - y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < _XY_TOL:
                node.send_direct()
                return
            heading = math.atan2(dy, dx)
            h_err = abs(_normalize_angle(heading - yaw))
            if h_err > 0.15:
                node.send_direct()
                self._spin_to(heading)
            speed = max(0.02, min(_DRIVE_SPEED, dist * 0.3))
            node.send_direct(linear_x=speed)
            time.sleep(_POLL_RATE)

    def _fine_tune(self, goal_x, goal_y, goal_yaw, hold_time=2.0):
        node = self._node
        print('  [微调] 精确定位中...')

        # 1. 位置修正
        x, y, yaw = node.get_pose()
        if x is not None:
            dist = math.sqrt((goal_x - x) ** 2 + (goal_y - y) ** 2)
            if dist >= _XY_TOL:
                print(f'  [微调] 位置偏差 {dist:.3f}m，修正中...')
                self._drive_to(goal_x, goal_y)

        # 2. 航向修正
        x, y, yaw = node.get_pose()
        if yaw is not None:
            yaw_err = abs(_normalize_angle(goal_yaw - yaw))
            if yaw_err >= _YAW_TOL:
                print(f'  [微调] 航向偏差 {math.degrees(yaw_err):.1f}°，修正中...')
                self._spin_to(goal_yaw)

        node.send_direct()

        # 3. 验证保持
        print(f'  [验证] 等待保持 {hold_time:.0f}s...')
        in_tol_since = time.time()
        while True:
            x, y, yaw = node.get_pose()
            if x is None:
                time.sleep(_POLL_RATE)
                continue
            dist = math.sqrt((goal_x - x) ** 2 + (goal_y - y) ** 2)
            yaw_err = abs(_normalize_angle(goal_yaw - yaw))
            ok = dist < _XY_TOL and yaw_err < _YAW_TOL

            if ok:
                held = time.time() - in_tol_since
                print(f'\r  [验证] dist={dist:.3f}m yaw={math.degrees(yaw_err):.1f}° '
                      f'保持 {held:.1f}/{hold_time:.0f}s  ', end='', flush=True)
                if held >= hold_time:
                    print()
                    return True
            else:
                in_tol_since = time.time()
                print(f'\r  [验证] dist={dist:.3f}m yaw={math.degrees(yaw_err):.1f}° '
                      f'偏移，重新微调  ', end='', flush=True)
                print()
                if dist >= _XY_TOL:
                    self._drive_to(goal_x, goal_y)
                if yaw_err >= _YAW_TOL:
                    self._spin_to(goal_yaw)
                node.send_direct()
                in_tol_since = time.time()

            time.sleep(_POLL_RATE)
