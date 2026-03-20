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
        self._odom_debug_logged = False
        self._tf_debug_logged = False
        # 20Hz 轮询底盘 SDK
        self.create_timer(0.05, self._poll_chassis_data)

        # === 速度命令 → 底盘 SDK ===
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
        """定时从底盘 SDK 获取里程计和 TF 数据并发布。"""
        try:
            odom_data = self.chassis.get_odom_data()
            if odom_data is not None:
                if not self._odom_debug_logged:
                    self.get_logger().info(
                        f'  Odom data type: {type(odom_data).__name__}, '
                        f'attrs: {[a for a in dir(odom_data) if not a.startswith("_")]}')
                    self.get_logger().info(f'  Odom data: {odom_data}')
                    self._odom_debug_logged = True
                self._publish_odom(odom_data)
        except Exception as e:
            if not self._odom_debug_logged:
                self.get_logger().warn(f'get_odom_data() failed: {e}')

        try:
            tf_data = self.chassis.get_tf_data()
            if tf_data is not None:
                if not self._tf_debug_logged:
                    self.get_logger().info(
                        f'  TF data type: {type(tf_data).__name__}, '
                        f'attrs: {[a for a in dir(tf_data) if not a.startswith("_")]}')
                    self.get_logger().info(f'  TF data: {tf_data}')
                    self._tf_debug_logged = True
                self._publish_tf(tf_data)
        except Exception as e:
            if not self._tf_debug_logged:
                self.get_logger().warn(f'get_tf_data() failed: {e}')

    def _publish_odom(self, data):
        """将 SDK odom 数据转换为 nav_msgs/Odometry 并发布。

        NOTE: 首次运行时先查看调试日志确认 data 的字段名，
        然后根据实际字段完善此方法。
        """
        msg = Odometry()
        msg.header.stamp = self.now()
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame

        # 尝试从常见字段名读取位置
        if hasattr(data, 'pose'):
            # 可能是 ROS Odometry 消息格式
            msg.pose = data.pose
        else:
            # 尝试直接属性
            pos = msg.pose.pose.position
            pos.x = getattr(data, 'x', getattr(data, 'position_x', 0.0))
            pos.y = getattr(data, 'y', getattr(data, 'position_y', 0.0))
            pos.z = getattr(data, 'z', getattr(data, 'position_z', 0.0))

            ori = msg.pose.pose.orientation
            ori.x = getattr(data, 'qx', getattr(data, 'orientation_x', 0.0))
            ori.y = getattr(data, 'qy', getattr(data, 'orientation_y', 0.0))
            ori.z = getattr(data, 'qz', getattr(data, 'orientation_z', 0.0))
            ori.w = getattr(data, 'qw', getattr(data, 'orientation_w', 1.0))

        if hasattr(data, 'twist'):
            msg.twist = data.twist

        self.odom_pub.publish(msg)

    def _publish_tf(self, data):
        """将 SDK TF 数据转换为 odom→base_link 变换并广播。

        NOTE: 首次运行时先查看调试日志确认 data 的字段名，
        然后根据实际字段完善此方法。
        """
        t = TransformStamped()
        t.header.stamp = self.now()
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame

        if hasattr(data, 'transforms'):
            # TFMessage 格式，取第一个 transform
            if data.transforms:
                tf = data.transforms[0]
                t.transform = tf.transform
        elif hasattr(data, 'transform'):
            t.transform = data.transform
        else:
            # 尝试直接属性
            t.transform.translation.x = getattr(data, 'x', getattr(data, 'translation_x', 0.0))
            t.transform.translation.y = getattr(data, 'y', getattr(data, 'translation_y', 0.0))
            t.transform.translation.z = getattr(data, 'z', getattr(data, 'translation_z', 0.0))
            t.transform.rotation.x = getattr(data, 'qx', getattr(data, 'rotation_x', 0.0))
            t.transform.rotation.y = getattr(data, 'qy', getattr(data, 'rotation_y', 0.0))
            t.transform.rotation.z = getattr(data, 'qz', getattr(data, 'rotation_z', 0.0))
            t.transform.rotation.w = getattr(data, 'qw', getattr(data, 'rotation_w', 1.0))

        self.tf_broadcaster.sendTransform(t)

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
