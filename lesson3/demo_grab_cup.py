"""
demo_grab_cup.py
订阅双目相机话题，实时检测杯子位置，控制机械臂抓取。

流程:
    1. 订阅左右目相机 ROS2 话题
    2. 调用 lesson2 的 CupDetector 识别杯子位置（相对底盘中心）
    3. 坐标转换：底盘中心 → 机械臂坐标系
    4. 控制机械臂移动到目标位置并抓取

坐标系关系（俯视图）:
    - 底盘中心: CupDetector 输出的坐标原点
    - 机械臂原点: 相对底盘中心偏移
      - x 方向偏移: +0.09 m（机械臂比底盘中心靠前）
      - y 方向偏移: +0.335 m（机械臂在底盘左侧）
    - 夹爪长度补偿: 0.07 m（末端到夹持点距离）

    转换公式:
        arm_x = cup_x - 0.09 - 0.07
        arm_y = cup_y - 0.335
        arm_z = cup_z

用法:
    python demo_grab_cup.py
"""

import sys
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

import numpy as np
import cv2
from sensor_msgs.msg import Image

# 导入项目根目录的统一配置
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config

# 导入 lesson2 的杯子检测能力
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lesson2'))
from cup_detector import CupDetector


# ------------------------------------------------------------------ #
#  坐标偏移                                                            #
# ------------------------------------------------------------------ #

ARM_OFFSET_X = Config.ARM_OFFSET_X
ARM_OFFSET_Y = Config.ARM_OFFSET_Y
ARM_OFFSET_Z = Config.ARM_OFFSET_Z
GRIPPER_LENGTH = Config.GRIPPER_LENGTH

# 机械臂末端姿态
GRASP_ROLL = 0.0
GRASP_PITCH = 0.0
GRASP_YAW = 0.0


def chassis_to_arm(cup_x, cup_y, cup_z):
    """底盘坐标 → 机械臂坐标"""
    arm_x = cup_x - ARM_OFFSET_X - GRIPPER_LENGTH
    arm_y = cup_y - ARM_OFFSET_Y
    arm_z = cup_z - ARM_OFFSET_Z
    return arm_x, arm_y, arm_z


def ros_image_to_cv2(msg: Image) -> np.ndarray:
    """将 ROS sensor_msgs/Image 转为 OpenCV BGR ndarray"""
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
#  ROS2 节点                                                           #
# ------------------------------------------------------------------ #

class GrabCupNode(Node):

    def __init__(self):
        super().__init__('grab_cup_node')
        self.get_logger().info('抓取节点已启动，等待相机图像...')

        # 视觉检测器
        self._detector = CupDetector()

        # 相机帧缓存
        self._latest_left = None
        self._latest_right = None

        # 订阅双目相机
        self.create_subscription(
            Image, Config.LEFT_CAM_TOPIC, self._cb_left, 10)
        self.create_subscription(
            Image, Config.RIGHT_CAM_TOPIC, self._cb_right, 10)

        # 等待图像就绪后执行一次抓取
        self._timer = self.create_timer(1.0, self._try_detect_and_grab)
        self._grabbed = False

    def _cb_left(self, msg: Image):
        self._latest_left = msg

    def _cb_right(self, msg: Image):
        self._latest_right = msg

    def _try_detect_and_grab(self):
        if self._grabbed:
            return

        if self._latest_left is None or self._latest_right is None:
            self.get_logger().info('等待相机图像...')
            return

        # 转换图像
        try:
            left_cv = ros_image_to_cv2(self._latest_left)
            right_cv = ros_image_to_cv2(self._latest_right)
        except Exception as e:
            self.get_logger().error(f'图像转换失败: {e}')
            return

        # 双目检测杯子
        result = self._detector.detect(left_cv, right_cv)
        if result is None:
            self.get_logger().info('未检测到杯子，继续扫描...')
            return

        cup_x, cup_y, cup_z = result.position
        self.get_logger().info(
            f'检测到杯子！ 底盘坐标: x={cup_x:.3f} y={cup_y:.3f} z={cup_z:.3f}  '
            f'置信度: {result.confidence:.2f}'
        )

        # 标记已抓取，停止定时器
        self._grabbed = True
        self._timer.cancel()

        # 执行抓取
        self._grab(cup_x, cup_y, cup_z)

        # 抓取完成后退出
        raise SystemExit

    def _grab(self, cup_x, cup_y, cup_z):
        """控制机械臂抓取杯子"""
        from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper, GalaxeaR1LiteTorso

        arm_x, arm_y, arm_z = chassis_to_arm(cup_x, cup_y, cup_z)
        self.get_logger().info(
            f'机械臂目标: x={arm_x:.3f} y={arm_y:.3f} z={arm_z:.3f}'
        )

        left_arm = GalaxeaA1X(robot_id=Config.LEFT_ARM_ID, mode='sim')
        left_gripper = GalaxeaG1Gripper(robot_id=Config.LEFT_GRIPPER_ID, mode='sim')
        torso = GalaxeaR1LiteTorso(robot_id=Config.TORSO_ID, mode='sim')

        try:
            # 1. 打开夹爪
            self.get_logger().info('[1/6] 打开夹爪')
            left_gripper.set_position(1.0)
            time.sleep(0.5)

            # 2. 移到杯子上方
            pre_z = arm_z + 0.10
            print(arm_x, arm_y, pre_z,GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            self.get_logger().info(f'[2/6] 移到预抓取位置 z={pre_z:.3f}')
            left_arm.move_to(arm_x, arm_y, arm_z + 0.15,GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            left_arm.move_to(arm_x, arm_y, arm_z ,GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            time.sleep(0.5)
            left_gripper.set_position(0.5)
            left_arm.move_to(arm_x, arm_y, arm_z + 0.15,GRASP_ROLL, GRASP_PITCH, GRASP_YAW)

            # # 3. 下降到抓取位置
            # self.get_logger().info(f'[3/6] 下降到抓取位置 z={arm_z:.3f}')
            # left_arm.move_to(arm_x, arm_y, arm_z,
            #                  GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            # time.sleep(1.0)

            # # 4. 闭合夹爪
            # self.get_logger().info('[4/6] 闭合夹爪')
            # left_gripper.set_position(0.5)
            # time.sleep(1.0)

            # # 5. 抬起
            # lift_z = arm_z + 0.15
            # self.get_logger().info(f'[5/6] 抬起杯子 z={lift_z:.3f}')
            # left_arm.move_to(arm_x, arm_y, lift_z,
            #                  GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            # time.sleep(1.0)

            # self.get_logger().info('[6/6] 抓取完成！')

        finally:
            left_arm.shutdown()
            left_gripper.shutdown()
            torso.shutdown()


# ------------------------------------------------------------------ #
#  入口                                                                #
# ------------------------------------------------------------------ #

def main(args=None):
    rclpy.init(args=args)
    node = GrabCupNode()

    try:
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
