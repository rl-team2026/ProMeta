"""
demo_ros2.py
订阅双目相机话题，实时检测杯子并输出其相对机器人的三维坐标。

用法:
    python demo_ros2.py
"""

import os
import sys

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

import numpy as np
import cv2
from sensor_msgs.msg import Image

# 导入项目根目录的统一配置
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from config import Config

# 将 cup_detector 加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector import CupDetector

# ------------------------------------------------------------------ #
#  配置                                                                #
# ------------------------------------------------------------------ #

LEFT_CAM_TOPIC  = Config.LEFT_CAM_TOPIC
RIGHT_CAM_TOPIC = Config.RIGHT_CAM_TOPIC
DETECT_INTERVAL = 1.0   # 检测间隔（秒）


# ------------------------------------------------------------------ #
#  工具函数                                                             #
# ------------------------------------------------------------------ #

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
#  节点                                                                #
# ------------------------------------------------------------------ #

class CupDetectorNode(Node):

    def __init__(self):
        super().__init__('cup_detector_node')
        self.get_logger().info('杯子检测节点已启动')

        # 初始化检测器
        self._detector = CupDetector()

        # 最新帧缓存
        self._latest_left = None
        self._latest_right = None

        # 订阅双目相机
        self.create_subscription(Image, LEFT_CAM_TOPIC,  self._cb_left,  10)
        self.create_subscription(Image, RIGHT_CAM_TOPIC, self._cb_right, 10)

        # 定时检测
        self.create_timer(DETECT_INTERVAL, self._on_detect)

    def _cb_left(self, msg: Image):
        self._latest_left = msg

    def _cb_right(self, msg: Image):
        self._latest_right = msg

    def _on_detect(self):
        if self._latest_left is None or self._latest_right is None:
            self.get_logger().info('等待相机图像...')
            return

        try:
            left_cv = ros_image_to_cv2(self._latest_left)
            right_cv = ros_image_to_cv2(self._latest_right)
        except Exception as e:
            self.get_logger().error(f'图像转换失败: {e}')
            return

        result = self._detector.detect(left_cv, right_cv)

        if result is None:
            self.get_logger().info('未检测到杯子')
        else:
            x, y, z = result.position
            self.get_logger().info(
                f'检测到杯子  '
                f'位置: x={x:.3f} y={y:.3f} z={z:.3f} (米)  '
                f'置信度: {result.confidence:.2f}  '
                f'视差: {result.disparity:.1f}px'
            )


# ------------------------------------------------------------------ #
#  入口                                                                #
# ------------------------------------------------------------------ #

def main(args=None):
    rclpy.init(args=args)
    node = CupDetectorNode()

    try:
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
