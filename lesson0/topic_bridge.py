#!/usr/bin/env python3
"""
topic_bridge.py - rabo 话题桥接 + 里程计/TF 发布节点
============================================================================

数据流：
  1. 激光雷达:  Config.LASER_SCAN_TOPIC  → [重写时间戳 + frame_id] → /scan
  2. 里程计:    chassis.get_odom_data()   → /odom
  3. TF:        chassis.get_odom_data()   → /tf (odom→base_link)
  4. 静态TF:    base_link → laser_frame

底盘控制由其他脚本通过 SDK 直接执行，本节点不处理速度命令。
============================================================================
"""

import argparse
import math
import os
import sys
import threading as _threading
import time as _time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, TransformStamped
import tf2_ros

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rabo_robocap import GalaxeaR1LiteChassis


LASER_X = 0.3
LASER_Y = 0.0
LASER_Z = 0.3


class TopicBridge(Node):
    """桥接 rabo 激光雷达话题到 Nav2，通过底盘 SDK 发布里程计和 TF。"""

    def __init__(self, robot_id, laser_topic, mode='sim'):
        super().__init__('topic_bridge')

        # Nav2 标准 frame 名称
        self.base_frame = 'base_link'
        self.odom_frame = 'odom'
        self.laser_frame = 'laser_frame'

        # === 底盘 SDK 初始化 (仅用于读取里程计) ===
        self.chassis = GalaxeaR1LiteChassis(
            robot_id=robot_id, mode=mode,
        )
        self._chassis_lock = _threading.Lock()
        self.get_logger().info(
            f'Chassis SDK initialized (id={robot_id}, mode={mode})')

        # === 静态 TF ===
        self.static_tf_broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        self._publish_laser_static_tf()
        self._publish_map_odom_static_tf()

        # === 激光雷达桥接 ===
        self.scan_sub = self.create_subscription(
            LaserScan, laser_topic, self.scan_callback, 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)

        # === /cmd_vel → SDK drive()/spin() (带迟滞防抖) ===
        self._cmd_vel_mode = 'stop'
        self._last_cmd_time = 0.0
        self._mode_switch_time = 0.0
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/cmd_vel', self._cmd_vel_callback, 10)
        # /cmd_vel_direct: 绕过迟滞直接控制底盘（微调阶段用）
        self.cmd_vel_direct_sub = self.create_subscription(
            Twist, '/cmd_vel_direct', self._cmd_vel_direct_callback, 10)
        self.create_timer(0.5, self._cmd_vel_watchdog)

        # === 里程计 + TF (通过 SDK 定时获取) ===
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self._last_odom_log_time = 0.0
        self.create_timer(0.02, self._poll_chassis_data)  # 50Hz

        self.get_logger().info('TopicBridge initialized')
        self.get_logger().info(f'  Scan: {laser_topic} -> /scan')
        self.get_logger().info(f'  CmdVel: /cmd_vel -> chassis SDK')
        self.get_logger().info(f'  Odom: chassis SDK -> /odom (50Hz)')
        self.get_logger().info(f'  TF:   chassis SDK -> /tf (odom->base_link)')

    def _publish_map_odom_static_tf(self):
        """发布 map → odom 静态变换 (identity)。
        odom 数据本身精度很高，定位完全依赖 odom，不使用 AMCL。"""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'map'
        t.child_frame_id = self.odom_frame
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)
        self.get_logger().info('  Static TF: map -> odom (identity, odom-based localization)')

    def _publish_laser_static_tf(self):
        """发布 base_link → laser_frame 静态变换。"""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.base_frame
        t.child_frame_id = self.laser_frame
        t.transform.translation.x = LASER_X
        t.transform.translation.y = LASER_Y
        t.transform.translation.z = LASER_Z
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)
        self.get_logger().info(
            f'  Static TF: {self.base_frame} -> {self.laser_frame} '
            f'({LASER_X}, {LASER_Y}, {LASER_Z})')

    def now(self):
        return self.get_clock().now().to_msg()

    # 迟滞阈值：避免 spin/drive 频繁切换（每次切换底盘速度归零）
    SPIN_ENTER_THRESHOLD = 0.3    # 从 drive/stop 进入 spin 需要的角速度
    SPIN_EXIT_THRESHOLD = 0.05    # 从 spin 退回 drive 的角速度
    MODE_HOLD_TIME = 0.5          # 最小模式保持时间(秒)

    def _cmd_vel_callback(self, msg: Twist):
        """将 /cmd_vel 转换为 SDK drive()/spin() 调用（带迟滞防抖）。"""
        now = _time.time()
        self._last_cmd_time = now
        angular_z = msg.angular.z
        linear_x = msg.linear.x

        self.get_logger().info(
            f'[CMD_VEL] linear_x={linear_x:.3f} angular_z={angular_z:.3f} '
            f'mode={self._cmd_vel_mode}')

        with self._chassis_lock:
            # 最小保持时间内不切换模式，只更新同模式速度
            if now - self._mode_switch_time < self.MODE_HOLD_TIME:
                if self._cmd_vel_mode == 'spin':
                    self.chassis.spin(angular_z)
                elif self._cmd_vel_mode == 'drive':
                    self.chassis.drive(linear_x)
                self.get_logger().debug(f'[CMD_VEL] hold mode={self._cmd_vel_mode}')
                return

            if self._cmd_vel_mode == 'spin':
                if abs(angular_z) < self.SPIN_EXIT_THRESHOLD and abs(linear_x) > 0.01:
                    self.chassis.drive(linear_x)
                    self._cmd_vel_mode = 'drive'
                    self._mode_switch_time = now
                    self.get_logger().info(f'[CMD_VEL] spin->drive linear={linear_x:.3f}')
                elif abs(angular_z) >= self.SPIN_EXIT_THRESHOLD:
                    self.chassis.spin(angular_z)
                else:
                    self.chassis.stop()
                    self._cmd_vel_mode = 'stop'
                    self._mode_switch_time = now
                    self.get_logger().info('[CMD_VEL] spin->stop')
            else:
                if abs(angular_z) > self.SPIN_ENTER_THRESHOLD:
                    self.chassis.spin(angular_z)
                    self._cmd_vel_mode = 'spin'
                    self._mode_switch_time = now
                    self.get_logger().info(f'[CMD_VEL] ->spin angular={angular_z:.3f}')
                elif abs(linear_x) > 0.01:
                    self.chassis.drive(linear_x)
                    self._cmd_vel_mode = 'drive'
                    self.get_logger().info(f'[CMD_VEL] ->drive linear={linear_x:.3f}')
                else:
                    if self._cmd_vel_mode != 'stop':
                        self.chassis.stop()
                        self._cmd_vel_mode = 'stop'
                        self.get_logger().info('[CMD_VEL] ->stop')

    def _cmd_vel_direct_callback(self, msg: Twist):
        """直接控制底盘，无迟滞。微调阶段使用。"""
        self._last_cmd_time = _time.time()
        angular_z = msg.angular.z
        linear_x = msg.linear.x

        with self._chassis_lock:
            if abs(angular_z) > 0.01:
                self.chassis.spin(angular_z)
                self._cmd_vel_mode = 'spin'
            elif abs(linear_x) > 0.005:
                self.chassis.drive(linear_x)
                self._cmd_vel_mode = 'drive'
            else:
                self.chassis.stop()
                self._cmd_vel_mode = 'stop'

    def _cmd_vel_watchdog(self):
        if _time.time() - self._last_cmd_time > 2.0 and self._cmd_vel_mode != 'stop':
            self.get_logger().warn('cmd_vel 超时，自动停止')
            with self._chassis_lock:
                self.chassis.stop()
            self._cmd_vel_mode = 'stop'

    def scan_callback(self, msg: LaserScan):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.laser_frame
        self.scan_pub.publish(msg)

    def _poll_chassis_data(self):
        """定时从底盘 SDK 获取里程计，同时发布 /odom 和 odom→base_link TF。"""
        try:
            odom_data = self.chassis.get_odom_data()
        except (TimeoutError, Exception) as e:
            if not hasattr(self, '_odom_warn_logged'):
                self.get_logger().warn(f'等待 odom 数据: {e}')
                self._odom_warn_logged = True
            return
        if odom_data is None:
            return
        self._odom_warn_logged = False

        stamp = self.now()
        pos = odom_data['position']
        ori = odom_data['orientation']

        # --- /odom 消息 ---
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        msg.pose.pose.position.x = pos['x']
        msg.pose.pose.position.y = pos['y']
        msg.pose.pose.position.z = pos['z']
        msg.pose.pose.orientation.x = ori['x']
        msg.pose.pose.orientation.y = ori['y']
        msg.pose.pose.orientation.z = ori['z']
        msg.pose.pose.orientation.w = ori['w']

        lv = odom_data['linear_velocity']
        av = odom_data['angular_velocity']
        msg.twist.twist.linear.x = lv['x']
        msg.twist.twist.linear.y = lv['y']
        msg.twist.twist.linear.z = lv['z']
        msg.twist.twist.angular.x = av['x']
        msg.twist.twist.angular.y = av['y']
        msg.twist.twist.angular.z = av['z']

        self.odom_pub.publish(msg)

        # --- TF (odom → base_link) ---
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation.x = pos['x']
        t.transform.translation.y = pos['y']
        t.transform.translation.z = pos['z']
        t.transform.rotation.x = ori['x']
        t.transform.rotation.y = ori['y']
        t.transform.rotation.z = ori['z']
        t.transform.rotation.w = ori['w']

        self.tf_broadcaster.sendTransform(t)

        # --- 每5秒打印一次 odom 位置 ---
        now_sec = _time.time()
        if now_sec - self._last_odom_log_time >= 5.0:
            yaw = math.atan2(
                2.0 * ori['w'] * ori['z'],
                1.0 - 2.0 * ori['z'] * ori['z'])
            self.get_logger().info(
                f'[ODOM] pos=({pos["x"]:.3f}, {pos["y"]:.3f}) '
                f'yaw={math.degrees(yaw):.1f}°')
            self._last_odom_log_time = now_sec


def main(robot_id, laser_topic, mode='sim'):
    rclpy.init()
    node = TopicBridge(robot_id=robot_id, laser_topic=laser_topic, mode=mode)
    try:
        from rclpy.executors import MultiThreadedExecutor
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Topic Bridge')
    parser.add_argument('--robot-id', required=True, help='底盘 robot ID')
    parser.add_argument('--laser-topic', required=True, help='rabo 激光雷达 topic')
    parser.add_argument('--mode', default='sim', help='sim 或 real')
    args = parser.parse_args()
    main(robot_id=args.robot_id, laser_topic=args.laser_topic, mode=args.mode)
