# Lesson 2：YOLOv8 + 双目相机 3D 咖啡杯定位

## 课程目标

在 Lesson 1 中，我们实现了机器人的自主导航。本课程进入**感知层**：让机器人用双目相机"看到"咖啡杯，并确定它在三维空间中的精确位置，为后续的抓取和配送任务提供目标坐标。

---

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                      双目相机                            │
│           左目图像              右目图像                  │
└──────────────┬──────────────────────┬───────────────────┘
               │                      │
               ▼                      ▼
   ┌───────────────────┐   ┌──────────────────────┐
   │   YOLOv8 目标检测  │   │  立体匹配（SGBM）      │
   │  输入：左目图像     │   │  输入：校正后双目图像   │
   │  输出：BBox (u,v)  │   │  输出：视差图 d(u,v)   │
   └─────────┬─────────┘   └──────────┬───────────┘
             │                         │
             └────────────┬────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │      深度计算          │
              │  Z = f × B / d        │
              │  X = (u-cx) × Z / f   │
              │  Y = (v-cy) × Z / f   │
              └──────────┬────────────┘
                         │
                         ▼
              ┌───────────────────────┐
              │    坐标系变换 (TF2)    │
              │  camera_frame         │
              │      → base_link      │
              │      → map            │
              └──────────┬────────────┘
                         │
                         ▼
              ┌───────────────────────┐
              │  咖啡杯三维坐标（地图） │
              │  /detected_cup/pose   │
              └───────────────────────┘
```

---

## 环境依赖

本项目**只需推理，不需要训练**。使用 ONNX 格式模型 + `onnxruntime` 进行推理，避免安装体积庞大的 PyTorch/ultralytics（数 GB）。

| 依赖 | 版本 | 用途 |
|------|------|------|
| Python | 3.10+ | 运行环境 |
| OpenCV | 4.x | 图像处理、立体匹配、标定 |
| onnxruntime | 1.17+ | YOLOv8 ONNX 模型推理（轻量） |
| ROS2 | Jazzy | 话题通信、TF 变换 |
| numpy | 1.24+ | 矩阵运算 |

```bash
pip install onnxruntime opencv-python numpy
sudo apt install ros-jazzy-cv-bridge ros-jazzy-tf2-ros
```

> **模型准备**：在有 GPU 的开发机上用 ultralytics 导出一次 ONNX 文件，之后只需将 `.onnx` 文件复制到机器人上即可。
>
> ```bash
> # 在开发机上执行一次（需要 ultralytics）
> yolo export model=yolov8n.pt format=onnx imgsz=640
> # 生成 yolov8n.onnx，拷贝到机器人 config/ 目录
> ```

---

## 技术路线详解

### Step 1：双目相机标定

在进行任何测量之前，必须先对相机进行标定，获取其内外参数。

**内参标定**（每个摄像头单独标定）：

| 参数 | 含义 |
|------|------|
| `fx`, `fy` | 焦距（单位：像素） |
| `cx`, `cy` | 主点（光学中心在图像中的像素坐标） |
| `k1`, `k2`, `p1`, `p2` | 畸变系数 |

**外参标定**（两个摄像头之间的相对位姿）：

| 参数 | 含义 |
|------|------|
| `R` | 旋转矩阵（3×3） |
| `T` | 平移向量（基线向量，单位：米） |
| `B` | 基线长度，通常为 `\|T\|`，典型值 0.06~0.12 m |

**标定工具**：

```bash
# 方法一：ROS2 相机标定包（推荐，实时可视化）
ros2 run camera_calibration cameracalibrator \
  --size 8x6 --square 0.025 \
  left:=/stereo/left/image_raw right:=/stereo/right/image_raw

# 方法二：OpenCV Python 脚本（离线处理棋盘格图片）
python3 stereo_calibrate.py --images ./calib_images/ --output stereo_calib.yaml
```

**输出文件** `stereo_calib.yaml`：

```yaml
# 相机内参（左目）
camera_matrix_left: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
dist_coeffs_left:   [k1, k2, p1, p2]

# 相机内参（右目）
camera_matrix_right: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
dist_coeffs_right:   [k1, k2, p1, p2]

# 外参
R: [...]   # 旋转矩阵 (3x3)
T: [B, 0, 0]  # 基线，单位：米
```

---

### Step 2：YOLOv8 目标检测

使用 YOLOv8 ONNX 模型在左目图像中检测咖啡杯，输出其在图像中的像素坐标。

**模型选择**：

| ONNX 模型 | 文件大小 | 速度 | 推荐场景 |
| --------- | ------- | ---- | ------- |
| `yolov8n.onnx` | ~6 MB | 最快 | 算力受限（树莓派/Jetson Nano） |
| `yolov8s.onnx` | ~22 MB | 快 | 一般机器人（Jetson Xavier） |
| 自训练导出的 ONNX | 自定义 | - | 提高咖啡杯检测精度（推荐） |

**推理代码**（仅需 `onnxruntime` + `opencv`，无需 PyTorch）：

```python
import cv2
import numpy as np
import onnxruntime as ort

# 加载 ONNX 模型（只需加载一次）
session = ort.InferenceSession("config/yolov8n.onnx", providers=["CPUExecutionProvider"])
INPUT_SIZE = 640   # YOLOv8 默认输入尺寸
CONF_THRES = 0.5   # 置信度阈值
CUP_CLASS  = 41    # COCO 数据集中 cup 的类别 ID（自训练模型改为 0）

def preprocess(image):
    """将 BGR 图像缩放并转为模型输入格式"""
    img = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return img.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)

def detect_cup(left_image):
    """
    在左目图像中检测咖啡杯
    返回：检测框中心点 (u, v)（原图像素坐标），未检测到返回 None
    """
    h, w = left_image.shape[:2]
    blob = preprocess(left_image)

    outputs = session.run(None, {session.get_inputs()[0].name: blob})[0]
    # outputs shape: (1, 84, num_boxes)，84 = 4(xywh) + 80(类别分数)
    preds = outputs[0].T  # (num_boxes, 84)

    best_box, best_conf = None, 0.0
    for pred in preds:
        scores = pred[4:]
        class_id = int(np.argmax(scores))
        conf = float(scores[class_id])
        if class_id != CUP_CLASS or conf < CONF_THRES:
            continue
        if conf > best_conf:
            best_conf = conf
            best_box = pred[:4]  # cx, cy, bw, bh（归一化）

    if best_box is None:
        return None

    # 还原到原图像素坐标
    cx, cy, bw, bh = best_box
    u = int(cx / INPUT_SIZE * w)
    v = int(cy / INPUT_SIZE * h)
    return (u, v)
```

> **注意**：若使用针对特定咖啡杯的自训练模型，将 `CUP_CLASS = 41` 改为 `CUP_CLASS = 0`。

---

### Step 3：双目深度计算

利用双目视差原理，将 2D 像素坐标转换为 3D 相机坐标。

#### 3.1 立体校正（Rectification）

消除双目图像的垂直方向偏差，使对应点在同一水平线上（外极线对齐）：

```python
import cv2
import numpy as np

# 加载标定结果
calib = cv2.FileStorage("stereo_calib.yaml", cv2.FILE_STORAGE_READ)
K_left  = calib.getNode("camera_matrix_left").mat()
D_left  = calib.getNode("dist_coeffs_left").mat()
K_right = calib.getNode("camera_matrix_right").mat()
D_right = calib.getNode("dist_coeffs_right").mat()
R       = calib.getNode("R").mat()
T       = calib.getNode("T").mat()

h, w = left_image.shape[:2]

# 计算校正映射
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    K_left, D_left, K_right, D_right, (w, h), R, T, alpha=0
)
map1_left,  map2_left  = cv2.initUndistortRectifyMap(K_left,  D_left,  R1, P1, (w,h), cv2.CV_16SC2)
map1_right, map2_right = cv2.initUndistortRectifyMap(K_right, D_right, R2, P2, (w,h), cv2.CV_16SC2)

# 校正图像
rect_left  = cv2.remap(left_image,  map1_left,  map2_left,  cv2.INTER_LINEAR)
rect_right = cv2.remap(right_image, map1_right, map2_right, cv2.INTER_LINEAR)
```

#### 3.2 视差计算（SGBM 算法）

```python
# SGBM 参数（根据实际相机调整）
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,   # 必须为 16 的倍数；基线越大或场景越近，值越大
    blockSize=9,          # 奇数，5~11 之间
    P1=8  * 3 * 9**2,
    P2=32 * 3 * 9**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32
)

disparity = stereo.compute(
    cv2.cvtColor(rect_left,  cv2.COLOR_BGR2GRAY),
    cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
).astype(np.float32) / 16.0  # SGBM 输出需除以 16 得到真实视差
```

#### 3.3 三维坐标计算

```
             ┌──────────────────────────────┐
             │  双目三角测量原理             │
             │                              │
  左目光心 O_L ────────────────── 右目光心 O_R
       │←────── 基线 B ──────────→│
       │                          │
       │     P(X,Y,Z) 咖啡杯       │
       │        /                 │
       │       /  Z               │
       │      /                   │
    图像平面 u_L              图像平面 u_R
             │                    │
    视差 d = u_L - u_R            │
             │                    │
    深度 Z = f × B / d            │
└──────────────────────────────────┘
```

```python
def pixel_to_3d(u, v, disparity_map, fx, cx, cy, baseline):
    """
    将像素坐标 (u, v) 转换为相机坐标系下的 3D 点

    参数：
        u, v        : YOLOv8 检测的 BBox 中心像素坐标
        disparity_map: SGBM 输出的视差图
        fx          : 焦距（像素）
        cx, cy      : 主点（像素）
        baseline    : 基线长度（米）

    返回：
        (X, Y, Z) 相机坐标系，单位：米
    """
    d = disparity_map[v, u]
    if d <= 0:
        return None  # 视差无效

    Z = fx * baseline / d          # 深度
    X = (u - cx) * Z / fx         # 水平偏移
    Y = (v - cy) * Z / fx         # 垂直偏移
    return (X, Y, Z)
```

---

### Step 4：坐标系变换

将相机坐标系下的 3D 点转换到地图坐标系，与 Lesson 1 的导航系统对接。

**坐标系关系**：

```
map
 └── odom
      └── base_link
           └── camera_link   ← 相机安装位置（固定外参）
```

**TF 发布（相机安装外参）**：

```python
# 在 URDF 或 launch 文件中定义 camera_link 相对 base_link 的位置
# 例如：相机安装在机器人前方 0.1m、高度 0.5m 处
ros2 run tf2_ros static_transform_publisher \
  0.1 0.0 0.5  0.0 0.0 0.0  base_link camera_link
```

**坐标变换代码**：

```python
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
import tf2_ros
import tf2_geometry_msgs

class CupLocalizer(Node):
    def __init__(self):
        super().__init__("cup_localizer")
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(PointStamped, "/detected_cup/pose", 10)

    def publish_cup_pose(self, X, Y, Z):
        # 构造相机坐标系下的点
        point_camera = PointStamped()
        point_camera.header.frame_id = "camera_link"
        point_camera.header.stamp    = self.get_clock().now().to_msg()
        point_camera.point.x = X
        point_camera.point.y = Y
        point_camera.point.z = Z

        # 变换到地图坐标系
        try:
            point_map = self.tf_buffer.transform(point_camera, "map")
            self.pub.publish(point_map)
            self.get_logger().info(
                f"咖啡杯位置（地图坐标）: x={point_map.point.x:.3f}, "
                f"y={point_map.point.y:.3f}, z={point_map.point.z:.3f}"
            )
        except tf2_ros.LookupException:
            self.get_logger().warn("TF 变换失败，等待坐标系建立...")
```

---

## ROS2 话题接口

| 话题 | 消息类型 | 方向 | 说明 |
|------|---------|------|------|
| `/stereo/left/image_raw` | `sensor_msgs/Image` | 订阅 | 左目原始图像 |
| `/stereo/right/image_raw` | `sensor_msgs/Image` | 订阅 | 右目原始图像 |
| `/detected_cup/pose` | `geometry_msgs/PointStamped` | 发布 | 咖啡杯三维坐标（地图坐标系） |
| `/detected_cup/marker` | `visualization_msgs/Marker` | 发布 | RViz2 可视化标记 |

---

## 关键参数说明

| 参数 | 典型值 | 说明 |
|------|--------|------|
| 基线 `B` | 0.06~0.12 m | 两摄像头光心间距，越大深度精度越高 |
| 焦距 `f` | 500~800 px | 由标定获得，与分辨率有关 |
| 图像分辨率 | 640×480 | 分辨率越高精度越高，但计算量增大 |
| `numDisparities` | 64~256 | 视差搜索范围，需为 16 的倍数 |
| `blockSize` | 5~15（奇数） | 匹配块大小，越大越平滑但细节越少 |
| YOLOv8 置信度阈值 | 0.5 | 低于此值的检测结果丢弃 |
| YOLOv8 NMS IOU 阈值 | 0.45 | 非极大值抑制阈值 |

---

## 调试与验证

### 可视化视差图

```bash
# 用伪彩色显示视差图，方便判断立体匹配质量
python3 -c "
import cv2, numpy as np
disp = np.load('disparity.npy')
disp_vis = cv2.applyColorMap(
    cv2.convertScaleAbs(disp, alpha=255/disp.max()), cv2.COLORMAP_JET)
cv2.imshow('Disparity', disp_vis); cv2.waitKey(0)
"
```

### RViz2 可视化

```bash
# 启动 RViz2，添加以下显示项：
# - Image (话题: /stereo/left/image_raw)  — 查看检测框
# - Marker (话题: /detected_cup/marker)  — 查看 3D 位置球体
# - TF                                   — 查看坐标系关系
rviz2
```

### 精度验证

```bash
# 实地测量咖啡杯距相机的真实距离，与程序输出对比
ros2 topic echo /detected_cup/pose

# 期望误差：
#   距离 0.5 m 以内：误差 < 2 cm
#   距离 0.5~1.5 m：误差 < 5 cm
#   距离 1.5 m 以上：误差增大（视差分辨率限制）
```

### 常见问题排查

| 现象 | 可能原因 | 解决方法 |
|------|---------|---------|
| 视差图噪点多 | `blockSize` 太小或光照不均 | 增大 `blockSize`，补充光源 |
| 深度值偏大 | 基线 `B` 输入单位错误 | 确认 `B` 单位为**米** |
| TF 变换失败 | `camera_link` 未发布 | 检查 static_transform_publisher |
| YOLOv8 未检测到 | 置信度阈值过高或类别 ID 错误 | 降低 `conf`，确认 `classes` 参数 |
| 左右图像不同步 | 相机驱动时间戳问题 | 使用硬件触发同步或时间戳对齐 |

---

## 与 Lesson 1 的联动

获取到咖啡杯的地图坐标后，可直接调用 Lesson 1 的导航接口，让机器人自主移动到咖啡杯旁边：

```python
# 结合 Lesson 1 的 run_goals.py，将检测坐标作为导航目标
from nav2_simple_commander.robot_navigator import BasicNavigator
from geometry_msgs.msg import PoseStamped

navigator = BasicNavigator()
goal = PoseStamped()
goal.header.frame_id = "map"
goal.pose.position.x = cup_x   # 来自 /detected_cup/pose
goal.pose.position.y = cup_y
navigator.goToPose(goal)
```

---

## 目录结构（规划）

```
lesson2/
├── README.md                      # 本文档（技术路线）
├── stereo_calibrate.py            # 双目标定脚本
├── detect_and_localize.py         # 主程序：检测 + 定位
├── config/
│   └── stereo_calib.yaml          # 标定结果（标定后生成）
└── tutorial/
    ├── step1_calibration.md       # 标定详细步骤
    ├── step2_yolo_detection.md    # YOLOv8 推理详解
    ├── step3_stereo_depth.md      # 双目深度计算详解
    └── step4_tf_transform.md      # 坐标系变换详解
```
