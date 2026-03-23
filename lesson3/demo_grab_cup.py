"""
demo_grab_cup.py
订阅双目相机话题，实时检测杯子位置，自动选择左/右臂抓取。

流程:
    1. 订阅左右目相机 ROS2 话题
    2. 调用 lesson2 的 CupDetector 识别杯子位置（相对底盘中心）
    3. 根据杯子的 y 坐标判断使用左臂还是右臂
       - cup_y > 0（杯子在机器人左侧）→ 左臂
       - cup_y <= 0（杯子在机器人右侧）→ 右臂
    4. 坐标转换：底盘中心 → 对应机械臂坐标系
    5. 控制机械臂移动到目标位置并抓取

坐标偏移:
    左臂: ARM_OFFSET_Y = +0.335 m（底盘左侧）
    右臂: ARM_OFFSET_Y = -0.335 m（底盘右侧，对称）
    两臂的 x、z 偏移和夹爪长度补偿相同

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
ARM_OFFSET_Y = Config.ARM_OFFSET_Y      # 左臂 y 偏移（正值=左侧）
ARM_OFFSET_Z = Config.ARM_OFFSET_Z
GRIPPER_LENGTH = Config.GRIPPER_LENGTH

# 机械臂末端姿态
GRASP_ROLL = 0.0
GRASP_PITCH = 0.0
GRASP_YAW = 0.0


def chassis_to_arm(cup_x, cup_y, cup_z, use_left=True):
    """
    底盘坐标 → 机械臂坐标。

    参数:
        cup_x, cup_y, cup_z: 杯子相对底盘中心的坐标
        use_left: True=左臂, False=右臂

    返回:
        (arm_x, arm_y, arm_z)
    """
    y_offset = ARM_OFFSET_Y if use_left else -ARM_OFFSET_Y
    arm_x = cup_x - ARM_OFFSET_X - GRIPPER_LENGTH
    arm_y = cup_y - y_offset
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
        self._detector = CupDetector(cup_type='ice')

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
        """根据杯子位置自动选择左/右臂抓取"""
        from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper, GalaxeaR1LiteTorso

        # 根据 y 坐标选择手臂：y > 0 在左侧用左臂，y <= 0 在右侧用右臂
        use_left = cup_y > 0
        side = '左' if use_left else '右'

        arm_x, arm_y, arm_z = chassis_to_arm(cup_x, cup_y, cup_z, use_left)
        self.get_logger().info(
            f'使用{side}臂抓取  '
            f'机械臂目标: x={arm_x:.3f} y={arm_y:.3f} z={arm_z:.3f}'
        )

        # 初始化对应侧的手臂和夹爪
        if use_left:
            arm = GalaxeaA1X(robot_id=Config.LEFT_ARM_ID, mode='sim')
            gripper = GalaxeaG1Gripper(robot_id=Config.LEFT_GRIPPER_ID, mode='sim')
        else:
            arm = GalaxeaA1X(robot_id=Config.RIGHT_ARM_ID, mode='sim')
            gripper = GalaxeaG1Gripper(robot_id=Config.RIGHT_GRIPPER_ID, mode='sim')

        torso = GalaxeaR1LiteTorso(robot_id=Config.TORSO_ID, mode='sim')

        try:
            arm.move_to(arm_x, arm_y, 0.15, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            gripper.set_position(1.0)
            torso.set_height(torso.get_height() - 0.15 )
            time.sleep(0.5)
            gripper.set_position(0.5)
            time.sleep(0.5)
            torso.set_height(torso.get_height() + 0.15 )
            if use_left:
                arm.move_to(0.2, -0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            else:
                arm.move_to(0.2, 0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)

            # status = False
            # height_offset = 0.0
            # for d in range(6,60):
            #     if arm.move_to(arm_x, arm_y, height_offset, GRASP_ROLL, GRASP_PITCH, GRASP_YAW):
            #         status = True
            #         height_offset = float(d/200)
            #         self.get_logger().info(f'{side}臂移动到抓取位置成功！，高度偏移: {float(d/200):.3f} m')
            #         break
            #     else:
            #         self.get_logger().warning(f'{side}臂移动到抓取位置失败，尝试增加高度偏移: {float(d/200):.3f} m')
            # if not status:
            #     self.get_logger().error(f'{side}臂移动到抓取位置失败！')
            #     return
            
            
            # torso.set_height(torso.get_height() - height_offset )# 降低躯干，准备抓取
            # gripper.set_position(0.5)
            # time.sleep(0.5)
               
            # torso.set_height(torso.get_height() + height_offset )   # 提升躯干，准备抓取
            # # 1. 打开夹爪
            # gripper.set_position(1.0)
            # time.sleep(0.5)

            # 2. 移到杯子上方 → 下降 → 夹取 → 抬起




            # if not ( arm.move_to(arm_x, arm_y, arm_z + 0.15, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)):
            #     print(f'{side}臂移动失败！',1)
            # if not arm.move_to(arm_x, arm_y, arm_z, GRASP_ROLL, GRASP_PITCH, GRASP_YAW):
            #     print(f'{side}臂移动失败！',2)
            # time.sleep(0.5)
            # gripper.set_position(0.5)
            # if not arm.move_to(arm_x, arm_y, arm_z + 0.15, GRASP_ROLL, GRASP_PITCH, GRASP_YAW):
            #     print(f'{side}臂移动失败！',3)

            # self.get_logger().info(f'{side}臂抓取完成！')

        finally:
            arm.shutdown()
            gripper.shutdown()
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
