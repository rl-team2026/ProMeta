#!/usr/bin/env python3
"""
topic_bridge.py - rabo 话题桥接 + 里程计/TF 发布节点
============================================================================

数据流：

  1. 激光雷达:  /{ns}/tp_lid_xxx      → [重写时间戳 + frame_id] → /scan
  2. 里程计:    chassis.get_odom_data() → /odom
  3. TF:        chassis.get_odom_data() → /tf (odom→base_link)

底盘控制由 run_goals.py 直接通过 SDK 执行，本节点不处理速度命令。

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
from geometry_msgs.msg import TransformStamped
import tf2_ros
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis


class TopicBridge(Node):
    """桥接 rabo 激光雷达话题到 Nav2，通过底盘 SDK 发布里程计和 TF。"""

    def __init__(self):
        super().__init__('topic_bridge')

        # Nav2 标准 frame 名称
        self.base_frame = 'base_link'
        self.odom_frame = 'odom'
        self.laser_frame = 'laser_frame'

        # === 底盘 SDK 初始化 (仅用于读取里程计) ===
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

        # === 激光雷达桥接 ===
        self.scan_sub = self.create_subscription(
            LaserScan, Config.LASER_SCAN_TOPIC, self.scan_callback, 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)

        # === 里程计 + TF (通过 SDK 定时获取) ===
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self._last_odom_log_time = 0.0
        self.create_timer(0.02, self._poll_chassis_data)  # 50Hz

        self.get_logger().info('TopicBridge initialized')
        self.get_logger().info(f'  Scan: {Config.LASER_SCAN_TOPIC} -> /scan')
        self.get_logger().info(f'  Odom: chassis SDK -> /odom (50Hz)')
        self.get_logger().info(f'  TF:   chassis SDK -> /tf (odom->base_link)')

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
        return self.get_clock().now().to_msg()

    def scan_callback(self, msg: LaserScan):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.laser_frame
        self.scan_pub.publish(msg)

    def _poll_chassis_data(self):
        """定时从底盘 SDK 获取里程计，同时发布 /odom 和 odom→base_link TF。"""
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
