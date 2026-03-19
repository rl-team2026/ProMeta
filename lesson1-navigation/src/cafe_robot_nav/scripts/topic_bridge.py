#!/usr/bin/env python3
"""
topic_bridge.py - rabo 话题桥接 + 底盘 SDK 控制节点
============================================================================

将 rabo 自定义命名空间下的话题桥接到 Nav2 标准话题，
并将 /cmd_vel 速度命令转换为底盘 SDK 的 drive/spin 调用。

数据流：

  1. 激光雷达:  /{ns}/tp_lid_xxx  → [重写时间戳 + frame_id] → /scan
  2. 里程计:    /{ns}/tp_odom_xxx → [重写时间戳 + frame_id] → /odom
  3. TF:        /{ns}/tp_tf       → [过滤 odom→base_link, 重写时间戳 + frame_id] → /tf
  4. 速度命令:  /cmd_vel (Twist)  → chassis SDK drive()/spin()/stop()

时间戳策略：
  所有转发的消息时间戳统一改写为当前系统时钟 (wall clock)。
  这样无论 rabo 内部使用什么时间基准 (仿真时间/系统时间)，
  Nav2 侧都能正常工作，也不需要 /clock 话题。
  适用于仿真和真机。
============================================================================
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import Twist
import tf2_ros
from geometry_msgs.msg import TransformStamped
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis


class TopicBridge(Node):
    """桥接 rabo 自定义话题到 Nav2 标准话题，通过 SDK 控制底盘。

    所有转发消息的时间戳统一改写为系统时钟，不依赖 use_sim_time。
    速度命令通过底盘 SDK 的 drive/spin 方法执行，不再转发到 rabo 话题。
    """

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

        # === 激光雷达桥接 ===
        self.scan_sub = self.create_subscription(
            LaserScan, Config.LASER_SCAN_TOPIC, self.scan_callback, 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)

        # === 里程计桥接 ===
        self.odom_sub = self.create_subscription(
            Odometry, Config.ODOM_TOPIC, self.odom_callback, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        # === TF 桥接 ===
        self.tf_sub = self.create_subscription(
            TFMessage, Config.TF_TOPIC, self.tf_callback, 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # === 速度命令 → 底盘 SDK ===
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10)

        self.get_logger().info('TopicBridge initialized')
        self.get_logger().info(f'  Scan: {Config.LASER_SCAN_TOPIC} -> /scan (frame: {self.laser_frame})')
        self.get_logger().info(f'  Odom: {Config.ODOM_TOPIC} -> /odom')
        self.get_logger().info(f'  TF:   {Config.TF_TOPIC} -> /tf')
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

    def odom_callback(self, msg: Odometry):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        self.odom_pub.publish(msg)

    def tf_callback(self, msg: TFMessage):
        """只保留 odom → base_link，重写时间戳和 frame_id。"""
        for transform in msg.transforms:
            raw_parent = transform.header.frame_id
            raw_child = transform.child_frame_id
            parent = self.map_frame_name(raw_parent)
            child = self.map_frame_name(raw_child)

            if not hasattr(self, '_tf_debug_logged'):
                self.get_logger().info(
                    f'  TF debug: raw="{raw_parent}"->"{raw_child}", '
                    f'mapped="{parent}"->"{child}"')
                self._tf_debug_logged = True

            if parent == 'odom' and child == 'base_link':
                transform.header.stamp = self.now()
                transform.header.frame_id = parent
                transform.child_frame_id = child
                self.tf_broadcaster.sendTransform(transform)

    def cmd_vel_callback(self, msg: Twist):
        """将 Twist 分解为 drive/spin/stop 调用。

        底盘只能直行或原地自转，不能同时执行。
        策略：旋转优先 — 当角速度超过阈值时只旋转，否则只直行。
        """
        linear_x = msg.linear.x
        angular_z = msg.angular.z

        if abs(angular_z) > Config.ANGULAR_PRIORITY_THRESHOLD:
            self.chassis.spin(angular_z)
        elif abs(linear_x) > Config.LINEAR_MIN_THRESHOLD:
            self.chassis.drive(linear_x)
        else:
            self.chassis.stop()

    def map_frame_name(self, frame_id: str) -> str:
        """将 rabo 内部 frame 名称映射为 Nav2 标准名称。"""
        if frame_id == 'odom' or 'odom' in frame_id.lower():
            return 'odom'
        if frame_id == Config.rabo_BASE_LINK:
            return 'base_link'
        if frame_id.startswith('link_') or 'link_' in frame_id:
            return 'base_link'
        return frame_id


    def destroy_node(self):
        """退出时确保底盘停止。"""
        self.chassis.stop()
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
