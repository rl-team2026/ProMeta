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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vision'))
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

# 放置关节角度预设 (第4关节 -1.45 让手臂更伸出, 确保杯子放到桌子中央)
LEFT_PLACE_JOINTS = [-0.33, 2.55, -1.20, -1.45, 0.33, 0.00]
RIGHT_PLACE_JOINTS = [0.33, 2.55, -1.20, -1.45, 0.33, 0.00]
TORSO_DROP = 0.28  # 增大下降距离, 确保杯子贴近桌面再释放

# 手臂收回安全位置 (笛卡尔坐标, 确保完全复位)
LEFT_RETRACT_POS = (0.2, -0.34, 0.25)
RIGHT_RETRACT_POS = (0.2, 0.34, 0.25)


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

        # 视觉检测器: 热咖啡 + 冰咖啡各一个, 双杯时分别检测对应类型
        detect_type = cup_type if cup_type in ('hot', 'ice') else 'hot'
        other_type = 'ice' if detect_type == 'hot' else 'hot'
        self._detector = DualCupDetector(cup_type=detect_type)
        self._detector_other = DualCupDetector(cup_type=other_type)
        self._last_use_left = True  # 记录上次取杯使用的手臂
        self._dual_mode = False     # 双杯模式标记, 确保初始为关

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
            time.sleep(0.3)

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
            time.sleep(2.0)  # 增加等待, 防止运动超时

            # 2. 躯干下降
            current_height = torso.get_height()
            self._node.get_logger().info(f'躯干下降 {TORSO_DROP}m (当前高度={current_height:.2f}m)...')
            torso.set_height(current_height - TORSO_DROP)
            time.sleep(2.0)

            # 3. 夹爪释放 (显式设置最大开度, 确保完全张开)
            self._node.get_logger().info('释放杯子...')
            gripper.set_position(1.0)  # 显式最大开度
            time.sleep(1.0)

            # 4. 躯干回到原始高度
            self._node.get_logger().info('躯干复位...')
            torso.set_height(current_height)
            time.sleep(2.0)

            # 5. 夹爪闭合 + 手臂完全复位
            gripper.set_position(0.5)  # 显式闭合
            time.sleep(1.5)
            # 先 home 再显式 move_to 收回, 确保完全复位
            arm.home()
            time.sleep(2.0)
            retract_pos = LEFT_RETRACT_POS if use_left else RIGHT_RETRACT_POS
            self._node.get_logger().info(f'{side}臂显式收回到安全位置...')
            arm.move_to(*retract_pos, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            time.sleep(2.0)

            self._node.get_logger().info(f'{side}臂放置完成')
            return True

        except Exception as e:
            self._node.get_logger().error(f'放置失败: {e}')
            return False

        finally:
            arm.shutdown()
            gripper.shutdown()
            torso.shutdown()
            time.sleep(0.3)  # 等待 ROS2 节点清理, 避免下个实例创建时冲突

    # -------------------------------------------------------------- #
    #  take_cup_dual (双臂同时抓取两杯)
    # -------------------------------------------------------------- #

    def take_cup_dual(self) -> bool:
        """
        双臂抓取两杯咖啡（左臂冰咖啡, 右臂热咖啡）。

        关键: 两臂的硬件实例在函数末尾统一 shutdown,
        中间不关闭, 避免第一杯因 arm_1.shutdown() 掉落。
        """
        from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper, GalaxeaR1LiteTorso

        # 等待相机数据
        self._node.get_logger().info('[双臂] 等待相机图像...')
        for _ in range(100):
            if self._latest_left is not None and self._latest_right is not None:
                break
            time.sleep(0.1)
        else:
            self._node.get_logger().error('[双臂] 相机图像超时')
            return False

        # 检测杯子
        try:
            left_cv = _ros_image_to_cv2(self._latest_left)
            right_cv = _ros_image_to_cv2(self._latest_right)
        except Exception as e:
            self._node.get_logger().error(f'[双臂] 图像转换失败: {e}')
            return False

        result = self._detector.detect(left_cv, right_cv)
        if result is None:
            self._node.get_logger().warn('[双臂] 未检测到杯子')
            return False

        cup_x, cup_y, cup_z = result.position
        self._node.get_logger().info(
            f'[双臂] 检测到杯子: x={cup_x:.3f} y={cup_y:.3f} z={cup_z:.3f}')

        # 冰咖啡在左(cup_y<0→左臂), 热咖啡在右(cup_y>0→右臂)
        use_left_1 = cup_y > 0
        side_1 = '左' if use_left_1 else '右'

        # --- 创建所有硬件实例 (不在中途关闭) ---
        if use_left_1:
            arm_1 = GalaxeaA1X(robot_id=self._left_arm_id, mode=self._mode)
            gripper_1 = GalaxeaG1Gripper(robot_id=self._left_gripper_id, mode=self._mode)
            arm_2 = GalaxeaA1X(robot_id=self._right_arm_id, mode=self._mode)
            gripper_2 = GalaxeaG1Gripper(robot_id=self._right_gripper_id, mode=self._mode)
        else:
            arm_1 = GalaxeaA1X(robot_id=self._right_arm_id, mode=self._mode)
            gripper_1 = GalaxeaG1Gripper(robot_id=self._right_gripper_id, mode=self._mode)
            arm_2 = GalaxeaA1X(robot_id=self._left_arm_id, mode=self._mode)
            gripper_2 = GalaxeaG1Gripper(robot_id=self._left_gripper_id, mode=self._mode)
        torso = GalaxeaR1LiteTorso(robot_id=self._torso_id, mode=self._mode)

        # 硬件创建后留时间给 ROS2 通信初始化
        time.sleep(0.3)

        # 先将两臂都移到安全位置, 避免从遗留位姿直接运动导致碰撞
        self._node.get_logger().info('[双臂] 双翼归位, 避免碰撞...')
        if use_left_1:
            arm_1.move_to(0.2, -0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            arm_2.move_to(0.2, 0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
        else:
            arm_1.move_to(0.2, 0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            arm_2.move_to(0.2, -0.34, 0.25, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
        time.sleep(0.3)

        grabbed_1 = False
        grabbed_2 = False
        try:
            # ---- 第1杯 (与 demo_grab_cup.py 完全一致的时序) ----
            self._node.get_logger().info(f'[双臂] 第1杯: 使用{side_1}臂')
            arm_x_1, arm_y_1, arm_z_1 = _chassis_to_arm(cup_x, cup_y, cup_z, use_left_1)
            arm_1.move_to(arm_x_1, arm_y_1, 0.15, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            self._node.get_logger().info(f'[双臂] 第1杯: 夹爪张开')
            gripper_1.set_position(1.0)
            height_before_1 = torso.get_height()
            torso.set_height(height_before_1 - 0.155)
            time.sleep(0.5)
            self._node.get_logger().info(f'[双臂] 第1杯: 夹爪闭合')
            gripper_1.set_position(0.5)
            grabbed_1 = True
            time.sleep(0.3)
            self._node.get_logger().info(f'[双臂] 第1杯: 二次挤压确保夹紧')
            gripper_1.set_position(0.3)
            time.sleep(0.3)
            torso.set_height(height_before_1)
            time.sleep(0.5)
            # 抓取后 home 归位 (紧凑位姿, 不挡另一臂)
            self._node.get_logger().info(f'[双臂] 第1杯: {side_1}臂回收...')
            arm_1.home()
            time.sleep(1.0)
            self._node.get_logger().info(f'[双臂] 第1杯 ({side_1}臂) 抓取完成')

            # ---- 第2杯: 使用另一臂 ----
            use_left_2 = not use_left_1
            side_2 = '左' if use_left_2 else '右'
            self._node.get_logger().info(f'[双臂] 第2杯: 使用{side_2}臂')

            # 根据第一杯类型选正确的检测器重检测第二杯
            # use_left_1=True → 第一杯是冰咖啡 → 第二杯是热咖啡 → 用主检测器
            # use_left_1=False → 第一杯是热咖啡 → 第二杯是冰咖啡 → 用备检测器
            second_detector = self._detector if use_left_1 else self._detector_other
            time.sleep(0.5)
            try:
                lcv = _ros_image_to_cv2(self._latest_left)
                rcv = _ros_image_to_cv2(self._latest_right)
                result2 = second_detector.detect(lcv, rcv)
            except Exception:
                result2 = None

            if result2 is not None:
                cx2, cy2, cz2 = result2.position
                ax2, ay2, az2 = _chassis_to_arm(cx2, cy2, cz2, use_left_2)
                self._node.get_logger().info(
                    f'[双臂] 第2杯检测成功: x={cx2:.3f} y={cy2:.3f} z={cz2:.3f} '
                    f'→ 机械臂目标: x={ax2:.3f} y={ay2:.3f}')
            else:
                ax2, ay2, az2 = _chassis_to_arm(cup_x, -cup_y, cup_z, use_left_2)
                self._node.get_logger().warn(
                    f'[双臂] 第2杯检测失败, 使用推算位置: '
                    f'cup_x={cup_x:.3f} flipped_y={-cup_y:.3f} '
                    f'→ 机械臂目标: x={ax2:.3f} y={ay2:.3f}')

            arm_2.move_to(ax2, ay2, 0.15, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
            self._node.get_logger().info(f'[双臂] 第2杯: 夹爪张开')
            gripper_2.set_position(1.0)
            height_before_2 = torso.get_height()
            # 推算位置可能略偏, 多降2cm确保够到
            torso.set_height(height_before_2 - 0.175)
            time.sleep(0.5)
            self._node.get_logger().info(f'[双臂] 第2杯: 夹爪闭合')
            gripper_2.set_position(0.5)
            grabbed_2 = True
            time.sleep(0.3)
            self._node.get_logger().info(f'[双臂] 第2杯: 二次挤压确保夹紧')
            gripper_2.set_position(0.3)
            time.sleep(0.3)
            torso.set_height(height_before_2)
            time.sleep(0.5)
            # 抓取后 home 归位 (紧凑位姿)
            self._node.get_logger().info(f'[双臂] 第2杯: {side_2}臂回收...')
            arm_2.home()
            time.sleep(1.0)
            self._node.get_logger().info(f'[双臂] 第2杯 ({side_2}臂) 抓取完成')

            self._last_use_left = True
            self._dual_mode = True
            self._node.get_logger().info('[双臂] 双杯抓取完成')
            return True

        except Exception as e:
            self._node.get_logger().error(f'[双臂] 抓取失败: {e}')
            # 释放已抓取的夹爪, 避免残留半抓状态
            if grabbed_1:
                try:
                    gripper_1.set_position(1.0)
                except Exception:
                    pass
            if grabbed_2:
                try:
                    gripper_2.set_position(1.0)
                except Exception:
                    pass
            return False
        finally:
            # 统一关闭所有硬件 (两臂都抓完或失败时)
            arm_1.shutdown()
            gripper_1.shutdown()
            arm_2.shutdown()
            gripper_2.shutdown()
            torso.shutdown()
            time.sleep(0.3)

    # -------------------------------------------------------------- #
    #  place_cup_dual (双臂依次放置)
    # -------------------------------------------------------------- #

    def place_cup_dual(self, first_use_left: bool = True) -> bool:
        """
        双臂依次放置咖啡杯。

        参数:
            first_use_left: 先用左臂放置 (True) 还是右臂 (False)
        """
        # 先放置第一杯
        ok1 = self.place_cup(use_left=first_use_left)
        # 再放置第二杯
        ok2 = self.place_cup(use_left=not first_use_left)
        self._dual_mode = False
        return ok1 and ok2

    # -------------------------------------------------------------- #
    #  shutdown
    # -------------------------------------------------------------- #

    def release_all(self):
        """重置双臂状态：释放夹爪、清除双杯模式标记。
        用于重规划后清理残留的臂状态。"""
        from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper
        arm_ids = [self._left_arm_id, self._right_arm_id]
        grip_ids = [self._left_gripper_id, self._right_gripper_id]
        self._dual_mode = False
        self._last_use_left = None
        for arm_id, grip_id in zip(arm_ids, grip_ids):
            try:
                arm = GalaxeaA1X(robot_id=arm_id, mode=self._mode)
                grip = GalaxeaG1Gripper(robot_id=grip_id, mode=self._mode)
                grip.release()
                arm.shutdown()
                grip.shutdown()
            except Exception:
                pass

    def shutdown(self):
        """清理 ROS2 资源。"""
        try:
            self._executor.shutdown()
        except Exception:
            pass
        try:
            self._node.destroy_node()
        except Exception:
            pass
