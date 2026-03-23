"""
serve.py — 咖啡杯抓取/放置服务类

整合 demo_grab_cup.py 和 demo_place_cup.py 的逻辑，
提供 take_cup() 和 place_cup() 两个方法。

用法:
    from serve import Serve

    serve = Serve(
        torso_id='...',
        left_arm_id='...', right_arm_id='...',
        left_gripper_id='...', right_gripper_id='...',
        left_cam_topic='/...', right_cam_topic='/...',
    )
    serve.take_cup()       # 视觉检测 + 自动抓取
    serve.place_cup()      # 放置杯子
    serve.shutdown()
"""

import sys
import os
import time
import threading

import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image

# 导入项目配置（坐标偏移常量）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config

# 导入杯子检测器
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lesson2'))
from cup_detector import DualCupDetector

# ------------------------------------------------------------------ #
#  常量
# ------------------------------------------------------------------ #

# 坐标偏移
ARM_OFFSET_X = Config.ARM_OFFSET_X
ARM_OFFSET_Y = Config.ARM_OFFSET_Y
ARM_OFFSET_Z = Config.ARM_OFFSET_Z
GRIPPER_LENGTH = Config.GRIPPER_LENGTH

# 抓取末端姿态
GRASP_ROLL = 0.0
GRASP_PITCH = 0.0
GRASP_YAW = 0.0

# 放置关节角度预设
LEFT_PLACE_JOINTS = [-0.33, 2.55, -1.20, -1.35, 0.33, 0.00]
RIGHT_PLACE_JOINTS = [0.33, 2.55, -1.20, -1.35, 0.33, 0.00]

TORSO_DROP = 0.28  # 放置时躯干下降距离 (m)


# ------------------------------------------------------------------ #
#  工具函数
# ------------------------------------------------------------------ #

def _chassis_to_arm(cup_x, cup_y, cup_z, use_left=True):
    """底盘坐标 → 机械臂坐标。"""
    y_offset = ARM_OFFSET_Y if use_left else -ARM_OFFSET_Y
    arm_x = cup_x - ARM_OFFSET_X - GRIPPER_LENGTH
    arm_y = cup_y - y_offset
    arm_z = cup_z - ARM_OFFSET_Z
    return arm_x, arm_y, arm_z


def _ros_image_to_cv2(msg: Image) -> np.ndarray:
    """将 ROS sensor_msgs/Image 转为 OpenCV BGR ndarray。"""
    dtype_map = {
        'rgb8':   (np.uint8,  3),
        'bgr8':   (np.uint8,  3),
        'rgba8':  (np.uint8,  4),
        'bgra8':  (np.uint8,  4),
        'mono8':  (np.uint8,  1),
        'mono16': (np.uint16, 1),
    }
    encoding = msg.encoding.lower()
    if encoding not in dtype_map:
        raise ValueError(f'不支持的图像编码: {msg.encoding}')

    dtype, channels = dtype_map[encoding]
    img = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.width, channels)

    if encoding == 'rgb8':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif encoding == 'rgba8':
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif encoding == 'bgra8':
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif encoding == 'mono8':
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    return img


# ------------------------------------------------------------------ #
#  Serve 类
# ------------------------------------------------------------------ #

class Serve:
    """咖啡杯抓取/放置服务。"""

    def __init__(
        self,
        torso_id: str,
        left_arm_id: str,
        right_arm_id: str,
        left_gripper_id: str,
        right_gripper_id: str,
        left_cam_topic: str,
        right_cam_topic: str,
        mode: str = 'sim',
        cup_type: str = None,
    ):
        self._torso_id = torso_id
        self._left_arm_id = left_arm_id
        self._right_arm_id = right_arm_id
        self._left_gripper_id = left_gripper_id
        self._right_gripper_id = right_gripper_id
        self._mode = mode

        # 视觉检测器
        self._detector = DualCupDetector(cup_type=cup_type)
        self._last_use_left = True  # 记录上次取杯使用的手臂

        # ROS2 节点 + 相机订阅
        self._node = Node('serve_node')
        self._latest_left = None
        self._latest_right = None
        self._node.create_subscription(
            Image, left_cam_topic, self._cb_left, 10)
        self._node.create_subscription(
            Image, right_cam_topic, self._cb_right, 10)

        # spin 线程
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(
            target=self._executor.spin, daemon=True)
        self._spin_thread.start()

        self._node.get_logger().info('Serve 初始化完成')

    def _cb_left(self, msg: Image):
        self._latest_left = msg

    def _cb_right(self, msg: Image):
        self._latest_right = msg

    # -------------------------------------------------------------- #
    #  take_cup
    # -------------------------------------------------------------- #

    def take_cup(self) -> bool:
        """视觉检测杯子位置，自动选择左/右臂抓取。"""
        from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper, GalaxeaR1LiteTorso

        # 等待相机数据
        self._node.get_logger().info('等待相机图像...')
        for _ in range(100):  # 最多 10s
            if self._latest_left is not None and self._latest_right is not None:
                break
            time.sleep(0.1)
        else:
            self._node.get_logger().error('相机图像超时')
            return False

        # 检测杯子
        try:
            left_cv = _ros_image_to_cv2(self._latest_left)
            right_cv = _ros_image_to_cv2(self._latest_right)
        except Exception as e:
            self._node.get_logger().error(f'图像转换失败: {e}')
            return False

        result = self._detector.detect(left_cv, right_cv)
        if result is None:
            self._node.get_logger().warn('未检测到杯子')
            return False

        cup_x, cup_y, cup_z = result.position
        self._node.get_logger().info(
            f'检测到杯子: x={cup_x:.3f} y={cup_y:.3f} z={cup_z:.3f} '
            f'置信度={result.confidence:.2f} '
            f'左目像素=({result.left_pixel[0]:.1f}, {result.left_pixel[1]:.1f}) '
            f'bbox={result.bbox} 视差={result.disparity:.1f}px')

        # 选择手臂
        use_left = cup_y > 0
        side = '左' if use_left else '右'
        self._node.get_logger().info(
            f'cup_y={cup_y:.4f} → {"cup_y>0 → 左臂" if use_left else "cup_y<=0 → 右臂"}')
        arm_x, arm_y, arm_z = _chassis_to_arm(cup_x, cup_y, cup_z, use_left)
        self._node.get_logger().info(
            f'使用{side}臂 目标: x={arm_x:.3f} y={arm_y:.3f} z={arm_z:.3f}')

        # 初始化硬件
        if use_left:
            arm = GalaxeaA1X(robot_id=self._left_arm_id, mode=self._mode)
            gripper = GalaxeaG1Gripper(robot_id=self._left_gripper_id, mode=self._mode)
        else:
            arm = GalaxeaA1X(robot_id=self._right_arm_id, mode=self._mode)
            gripper = GalaxeaG1Gripper(robot_id=self._right_gripper_id, mode=self._mode)
        torso = GalaxeaR1LiteTorso(robot_id=self._torso_id, mode=self._mode)

        try:
            # 移到目标上方
            arm.move_to(arm_x, arm_y, 0.15, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            # 夹爪张开
            gripper.release()
            time.sleep(0.5)
            # 躯干下降
            torso.set_height(torso.get_height() - 0.155)
            time.sleep(0.5)
            # 夹爪抓取
            gripper.grasp()
            time.sleep(0.5)
            # 躯干抬升
            torso.home()
            time.sleep(0.5)
            # 手臂收回
            if use_left:
                arm.move_to(0.2, -0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            else:
                arm.move_to(0.2, 0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)

            self._last_use_left = use_left
            self._node.get_logger().info(f'{side}臂抓取完成')
            return True

        except Exception as e:
            self._node.get_logger().error(f'抓取失败: {e}')
            return False

        finally:
            arm.shutdown()
            gripper.shutdown()
            torso.shutdown()

    # -------------------------------------------------------------- #
    #  place_cup
    # -------------------------------------------------------------- #

    def place_cup(self, use_left: bool = None) -> bool:
        """放置咖啡杯。"""
        from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper, GalaxeaR1LiteTorso

        if use_left is None:
            use_left = self._last_use_left
        side = '左' if use_left else '右'
        self._node.get_logger().info(f'使用{side}臂放置咖啡杯')

        if use_left:
            arm = GalaxeaA1X(robot_id=self._left_arm_id, mode=self._mode)
            gripper = GalaxeaG1Gripper(robot_id=self._left_gripper_id, mode=self._mode)
        else:
            arm = GalaxeaA1X(robot_id=self._right_arm_id, mode=self._mode)
            gripper = GalaxeaG1Gripper(robot_id=self._right_gripper_id, mode=self._mode)
        torso = GalaxeaR1LiteTorso(robot_id=self._torso_id, mode=self._mode)

        try:
            # 1. 机械臂伸出到放置位置
            joints = LEFT_PLACE_JOINTS if use_left else RIGHT_PLACE_JOINTS
            self._node.get_logger().info(f'{side}臂伸出...')
            arm.move_joints(joints)
            time.sleep(1.0)

            # 2. 躯干下降
            current_height = torso.get_height()
            self._node.get_logger().info(f'躯干下降 {TORSO_DROP}m...')
            torso.set_height(current_height - TORSO_DROP)
            time.sleep(1.0)

            # 3. 夹爪释放
            self._node.get_logger().info('释放杯子...')
            gripper.release()
            time.sleep(0.5)

            # 4. 躯干复位
            torso.home()
            time.sleep(1.0)

            # 5. 夹爪闭合 + 手臂 home
            gripper.grasp()
            time.sleep(0.5)
            arm.home()
            time.sleep(0.5)

            self._node.get_logger().info(f'{side}臂放置完成')
            return True

        except Exception as e:
            self._node.get_logger().error(f'放置失败: {e}')
            return False

        finally:
            arm.shutdown()
            gripper.shutdown()
            torso.shutdown()

    # -------------------------------------------------------------- #
    #  shutdown
    # -------------------------------------------------------------- #

    def shutdown(self):
        """清理资源。"""
        self._executor.shutdown()
        self._node.destroy_node()
