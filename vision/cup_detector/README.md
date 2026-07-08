# Cup Detector — 双目杯子检测与3D定位

输入左右目相机图像，检测杯子并返回其三维世界坐标。

## 依赖安装

```bash
pip install opencv-python numpy onnxruntime
```

## 使用方式

### Python API

```python
import cv2
from cup_detector import CupDetector

# 通过 cup_type 指定杯子类型
detector_hot = CupDetector(cup_type='hot')   # 热杯（默认）
detector_ice = CupDetector(cup_type='ice')   # 冰杯

left_img = cv2.imread('left.png')
right_img = cv2.imread('right.png')

result = detector_hot.detect(left_img, right_img)

if result is None:
    print('未检测到杯子')
else:
    x, y, z = result.position
    print(f'杯子坐标: x={x:.4f}, y={y:.4f}, z={z:.4f} (米)')
```

支持的杯子类型：

| cup_type | 模型文件 | 标定文件 |
|----------|----------|----------|
| `hot`（默认） | `coffe_cup_hot.onnx` | `stereo_calib.yaml` |
| `ice` | `coffee_cpu_ice.onnx` | `stereo_calib_ice.yaml` |

### 命令行

```bash
python -m cup_detector left.png right.png
```

指定自定义模型和标定文件：

```bash
python -m cup_detector --onnx model.onnx --calib calib.yaml --left left.png --right right.png
```

## 返回结果

`detect()` 返回 `CupDetection` 对象，未检测到返回 `None`。

| 字段 | 类型 | 说明 |
|------|------|------|
| `position` | `(float, float, float)` | 世界坐标 (x, y, z)，单位：米 |
| `camera_position` | `(float, float, float)` | 相机坐标系下的坐标 |
| `left_pixel` | `(float, float)` | 左目图像中杯子中心像素坐标 |
| `right_pixel` | `(float, float)` | 右目图像中杯子中心像素坐标 |
| `disparity` | `float` | 左右目视差（像素） |
| `bbox` | `(int, int, int, int)` | 左目检测框 (x1, y1, x2, y2) |
| `confidence` | `float` | YOLO 检测置信度 |

## ROS2 集成示例

```python
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
import numpy as np
import cv2

from cup_detector import CupDetector


class CupLocalizerNode(Node):
    def __init__(self):
        super().__init__('cup_localizer')
        self.detector = CupDetector(cup_type='hot')
        self.latest_left = None
        self.latest_right = None

        self.create_subscription(Image, '/stereo/left/image_raw', self._cb_left, 10)
        self.create_subscription(Image, '/stereo/right/image_raw', self._cb_right, 10)
        self.pub = self.create_publisher(PointStamped, '/detected_cup/pose', 10)
        self.create_timer(0.1, self._detect)

    def _cb_left(self, msg):
        self.latest_left = self._to_cv2(msg)

    def _cb_right(self, msg):
        self.latest_right = self._to_cv2(msg)

    def _detect(self):
        if self.latest_left is None or self.latest_right is None:
            return

        result = self.detector.detect(self.latest_left, self.latest_right)
        if result is None:
            return

        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_link'
        msg.point.x, msg.point.y, msg.point.z = result.camera_position
        self.pub.publish(msg)

        x, y, z = result.position
        self.get_logger().info(f'杯子位置: ({x:.3f}, {y:.3f}, {z:.3f})')

    def _to_cv2(self, msg):
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == 'rgb8':
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
```

## 性能

- 单次检测耗时：~17ms（Apple M3 Max CPU）
- 定位精度：平均误差 1.6mm，最大误差 6.0mm

## 文件结构

```
cup_detector/
├── __init__.py
├── __main__.py              # 命令行入口
├── detector.py              # CupDetector 核心类（含 CUP_TYPES 注册表）
├── README.md
└── config/
    ├── coffe_cup_hot.onnx       # 热杯 YOLO 模型
    ├── stereo_calib.yaml        # 热杯标定参数
    ├── coffee_cpu_ice.onnx      # 冰杯 YOLO 模型
    └── stereo_calib_ice.yaml    # 冰杯标定参数
```
