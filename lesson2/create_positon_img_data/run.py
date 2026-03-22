import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
import random, math, os, csv
from datetime import datetime

import numpy as np
import cv2,time
from sensor_msgs.msg import Image

from ros_gz_interfaces.srv import SetEntityPose
from ros_gz_interfaces.msg import Entity
from geometry_msgs.msg import Pose, Point, Quaternion

# 
# ------------------------------------------------------------------ #
#  常量配置                                                             #
# ------------------------------------------------------------------ #

DATA_DIR        = os.path.join(os.path.dirname(__file__), 'data_'+str(time.time()))
CSV_PATH        = os.path.join(DATA_DIR, 'mapping.csv')
CSV_HEADERS     = ['timestamp', 'pos_x', 'pos_y', 'pos_z', 'left_image', 'right_image']
# 从项目根目录统一配置导入相机话题
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import Config
LEFT_CAM_TOPIC  = Config.LEFT_CAM_TOPIC
RIGHT_CAM_TOPIC = Config.RIGHT_CAM_TOPIC
CAPTURE_DELAY   = 0.8    # 物体移动后等待图像稳定的时间（秒）
TOTAL_SAMPLES   = 100    # 采集总次数


# ------------------------------------------------------------------ #
#  工具函数                                                             #
# ------------------------------------------------------------------ #

def ros_image_to_cv2(msg: Image) -> np.ndarray:
    """将 ROS sensor_msgs/Image 转为 OpenCV BGR ndarray，无需 cv_bridge"""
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


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, 'w', newline='') as f:
            csv.writer(f).writerow(CSV_HEADERS)


def append_csv_row(row: dict):
    with open(CSV_PATH, 'a', newline='') as f:
        csv.DictWriter(f, fieldnames=CSV_HEADERS).writerow(row)


# ------------------------------------------------------------------ #
#  节点                                                                #
# ------------------------------------------------------------------ #

class TestNode(Node):
    """测试节点"""

    def __init__(self):
        super().__init__('test_node')
        self.get_logger().info('Hi from testnode.')

        ensure_data_dir()

        # 最新帧缓存
        self._latest_left:  Image | None = None
        self._latest_right: Image | None = None

        # 当前待拍摄的物体位置
        self._pending_pos:    tuple[float, float, float] | None = None
        self._capture_timer = None
        self._sample_index  = 0

        # 相机订阅
        self.create_subscription(Image, LEFT_CAM_TOPIC,  self._cb_left,  10)
        self.create_subscription(Image, RIGHT_CAM_TOPIC, self._cb_right, 10)

        # SetEntityPose 客户端
        self.set_pose_client = self.create_client(
            SetEntityPose,
            '/world/ww9f8b86e83c534462a65579d1407dc59f/set_pose'
        )

        # 主循环定时器：每 3 秒随机移动一次物体
        self.create_timer(3.0, self.move_robot_callback)

    # ------------------------------------------------------------------ #
    #  相机回调                                                             #
    # ------------------------------------------------------------------ #

    def _cb_left(self, msg: Image):
        self._latest_left = msg

    def _cb_right(self, msg: Image):
        self._latest_right = msg

    # ------------------------------------------------------------------ #
    #  移动物体                                                             #
    # ------------------------------------------------------------------ #

    def move_robot_callback(self):
        # 已达到采集上限则不再移动
        if self._sample_index >= TOTAL_SAMPLES:
            return

        a = random.uniform(3.3,   3.6)
        b = random.uniform(-3.35, -2.65)
        c = 0.6670

        req = SetEntityPose.Request()
        req.entity = Entity()
        # req.entity.name = 'thing_fef4bf36-401d-496f-ad04-b3b4cc6930ce'
        req.entity.name = 'thing_e8122bce-fa41-4f9a-88db-b85189ca46d1'
        req.entity.type = 2  # MODEL
        req.pose = Pose()
        req.pose.position = Point(x=a, y=b, z=c)

        self._pending_pos = (a, b, c)
        future = self.set_pose_client.call_async(req)
        future.add_done_callback(self._on_pose_set)

    # ------------------------------------------------------------------ #
    #  Pose 设置完成 → 启动延时拍照                                          #
    # ------------------------------------------------------------------ #

    def _on_pose_set(self, future):
        try:
            future.result()
        except Exception as e:
            self.get_logger().error(f'SetEntityPose 失败: {e}')
            return

        if self._pending_pos is None:
            return

        # 取消上一个未触发的拍照定时器
        if self._capture_timer is not None:
            self._capture_timer.cancel()

        self._capture_timer = self.create_timer(CAPTURE_DELAY, self._capture_and_save)

    # ------------------------------------------------------------------ #
    #  拍照并保存                                                           #
    # ------------------------------------------------------------------ #

    def _capture_and_save(self):
        # 单次触发：立即取消定时器
        if self._capture_timer is not None:
            self._capture_timer.cancel()
            self._capture_timer = None

        if self._latest_left is None or self._latest_right is None:
            self.get_logger().warn('相机帧尚未就绪，跳过本次采集')
            return

        if self._pending_pos is None:
            return

        pos_x, pos_y, pos_z = self._pending_pos
        ts  = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        idx = self._sample_index
        self._sample_index += 1

        left_filename  = f'left_{idx:05d}_{ts}.png'
        right_filename = f'right_{idx:05d}_{ts}.png'
        left_path      = os.path.join(DATA_DIR, left_filename)
        right_path     = os.path.join(DATA_DIR, right_filename)

        try:
            left_cv  = ros_image_to_cv2(self._latest_left)
            right_cv = ros_image_to_cv2(self._latest_right)
        except Exception as e:
            self.get_logger().error(f'图像转换失败: {e}')
            return

        cv2.imwrite(left_path,  left_cv)
        cv2.imwrite(right_path, right_cv)

        append_csv_row({
            'timestamp':   ts,
            'pos_x':       f'{(pos_x - 2.6):.4f}',
            'pos_y':       f'{(pos_y + 3.0):.4f}',
            'pos_z':       f'{(pos_z + 0.32):.4f}',
            'left_image':  os.path.join('data', left_filename),
            'right_image': os.path.join('data', right_filename),
        })

        self.get_logger().info(
            f'[{idx + 1}/{TOTAL_SAMPLES}] 采集完成  '
            f'pos=({pos_x:.3f}, {pos_y:.3f}, {pos_z:.3f})'
            f'  →  {left_filename} / {right_filename}'
        )
        self._pending_pos = None

        # 达到目标数量，优雅退出
        if self._sample_index >= TOTAL_SAMPLES:
            self.get_logger().info(f'已完成全部 {TOTAL_SAMPLES} 次采集，退出。')
            raise SystemExit


# ------------------------------------------------------------------ #
#  入口                                                                #
# ------------------------------------------------------------------ #

def main(args=None):
    rclpy.init(args=args)
    node = TestNode()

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