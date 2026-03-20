#!/usr/bin/env python3
"""
topic_bridge.py - rabo 话题桥接 + 底盘 SDK 控制节点
============================================================================

数据流：

  1. 激光雷达:  /{ns}/tp_lid_xxx  → [重写时间戳 + frame_id] → /scan
  2. 里程计:    chassis.get_odom_data() → /odom
  3. TF:        chassis.get_tf_data()   → /tf (odom→base_link)
  4. 速度命令:  /cmd_vel (Twist)        → chassis SDK drive()/spin()/stop()

时间戳策略：
  所有发布的消息时间戳统一使用当前系统时钟 (wall clock)。
============================================================================
"""

import math
import time as _time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, TransformStamped
import tf2_ros
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis


class TopicBridge(Node):
    """桥接 rabo 激光雷达话题到 Nav2，通过底盘 SDK 获取里程计/TF 并控制底盘。"""

    def __init__(self):
        super().__init__('topic_bridge')

        # Nav2 标准 frame 名称
        self.base_frame = 'base_link'
        self.odom_frame = 'odom'
        self.laser_frame = 'laser_frame'

        # === 底盘 SDK 初始化 ===
        self.chassis = GalaxeaR1LiteChassis(
            robot_id=Config.CHASSIS_ROBOT_ID,
            mode=Config.CHASSIS_MODE,
        )
        self.get_logger().info(
            f'Chassis SDK initialized (id={Config.CHASSIS_ROBOT_ID}, '
            f'mode={Config.CHASSIS_MODE})')

        # === base_link → laser_frame 静态 TF ===
        self.static_tf_broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        self._publish_laser_static_tf()

        # === 激光雷达桥接 (仍通过话题) ===
        self.scan_sub = self.create_subscription(
            LaserScan, Config.LASER_SCAN_TOPIC, self.scan_callback, 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)

        # === 里程计 + TF (通过 SDK 定时获取) ===
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.create_timer(0.02, self._poll_chassis_data)  # 50Hz

        # === 诊断日志 ===
        self._last_odom_log_time = 0.0

        # === 速度命令 → 底盘 SDK ===
        self._last_cmd = None  # 避免重复发送相同命令
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10)

        self.get_logger().info('TopicBridge initialized')
        self.get_logger().info(f'  Scan: {Config.LASER_SCAN_TOPIC} -> /scan')
        self.get_logger().info(f'  Odom: chassis SDK -> /odom')
        self.get_logger().info(f'  TF:   chassis SDK -> /tf (odom->base_link)')
        self.get_logger().info(f'  Cmd:  /cmd_vel -> chassis SDK (drive/spin)')

    def _publish_laser_static_tf(self):
        """发布 base_link → laser_frame 静态变换。"""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.base_frame
        t.child_frame_id = self.laser_frame
        t.transform.translation.x = Config.LASER_X
        t.transform.translation.y = Config.LASER_Y
        t.transform.translation.z = Config.LASER_Z
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)
        self.get_logger().info(
            f'  Static TF: {self.base_frame} -> {self.laser_frame} '
            f'({Config.LASER_X}, {Config.LASER_Y}, {Config.LASER_Z})')

    def now(self):
        """当前系统时钟时间戳。"""
        return self.get_clock().now().to_msg()

    def scan_callback(self, msg: LaserScan):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.laser_frame
        self.scan_pub.publish(msg)

    def _poll_chassis_data(self):
        """定时从底盘 SDK 获取里程计数据，同时发布 /odom 和 odom→base_link TF。

        只调用一次 get_odom_data()，用同一份数据构建 odom 消息和 TF，
        确保两者完全一致，避免 AMCL 运动模型因数据不一致而发散。
        """
        odom_data = self.chassis.get_odom_data()
        if odom_data is None:
            return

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

        # --- TF (odom → base_link)，用同一份位置数据 ---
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

        # --- 每2秒打印一次 odom 位置 ---
        now_sec = _time.time()
        if now_sec - self._last_odom_log_time >= 2.0:
            yaw = math.atan2(
                2.0 * ori['w'] * ori['z'],
                1.0 - 2.0 * ori['z'] * ori['z'])
            self.get_logger().info(
                f'[ODOM] pos=({pos["x"]:.3f}, {pos["y"]:.3f}) '
                f'yaw={yaw:.3f} '
                f'vel=({lv["x"]:.3f}, {av["z"]:.3f})')
            self._last_odom_log_time = now_sec

    def cmd_vel_callback(self, msg: Twist):
        """将 Twist 分解为 drive/spin/stop 调用。

        底盘只能直行或原地自转，不能同时执行。
        策略：旋转优先 — 当角速度超过阈值时只旋转，否则只直行。
        跳过与上次相同的命令，减少 SDK 调用延迟。
        """
        linear_x = msg.linear.x
        angular_z = msg.angular.z

        # RPP 在 spin 模式: linear.x=0, angular.z≠0
        # RPP 在 drive 模式: linear.x≠0, angular.z≈0
        if abs(angular_z) > Config.ANGULAR_PRIORITY_THRESHOLD and abs(linear_x) < Config.LINEAR_MIN_THRESHOLD:
            cmd = ('spin', round(angular_z, 3))
        elif abs(linear_x) > Config.LINEAR_MIN_THRESHOLD:
            cmd = ('drive', round(linear_x, 3))
        else:
            cmd = ('stop', 0)

        if cmd == self._last_cmd:
            return

        self.get_logger().info(
            f'[CMD] {self._last_cmd} -> {cmd}  '
            f'(raw: linear={linear_x:.4f}, angular={angular_z:.4f})')
        self._last_cmd = cmd

        if cmd[0] == 'spin':
            self.chassis.spin(cmd[1])
        elif cmd[0] == 'drive':
            self.chassis.drive(cmd[1])
        else:
            self.chassis.stop()

    def destroy_node(self):
        """退出时确保底盘停止。"""
        try:
            self.chassis.stop()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TopicBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
