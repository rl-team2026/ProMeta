# Navigation：环境搭建与底盘控制入门

## 一、课程目标

欢迎来到咖啡厅服务机器人项目！在正式开始各个功能模块的学习之前，你需要先搭建好开发环境，并了解整个项目的全貌。

本课程是整个系列的**起点**——你将完成环境配置、理解项目结构，并通过控制机器人底盘迈出第一步。

**完成本课程后，你将获得：**

- 一个可运行的开发环境（rabo 仿真 + ROS2 + Python 依赖）
- 对整个咖啡厅服务机器人项目的全局理解
- 能够控制机器人底盘进行基本运动（前进、后退、旋转）
- 掌握 SLAM 建图和导航目标点设定的操作流程

---

## 二、项目全局概览

本项目的最终目标是构建一个**咖啡厅服务机器人**：它能接受顾客点单，自主导航到吧台取咖啡，再送到指定桌位。整个能力被拆分为四节课：

| 课程 | 主题 | 核心能力 |
|------|------|----------|
| **Navigation**（本课） | 环境搭建与底盘控制 | 环境配置、底盘驱动、SLAM 建图、自主导航 |
| **Vision** | 双目视觉咖啡杯识别 | YOLO 目标检测、双目测距、3D 定位 |
| **Manipulation** | 机械臂抓取与放置 | 机械臂控制、坐标变换、抓取策略 |
| **Integration** | 系统集成与对话交互 | LLM 对话、完整送餐流程 |

每节课都在前一节的基础上叠加新能力，最终在 Integration 中整合为完整的送餐机器人。

---

## 三、环境准备

### 3.1 硬件/平台要求

本项目基于 **rabo 云仿真平台**运行，不需要实体机器人。你需要：

- 一台 Linux/macOS 开发机
- 网络连接（访问 rabo 仿真平台）
- Python 3.8+

### 3.2 ROS2 安装

本项目使用 **ROS2 Jazzy**，请参考 ROS2 官方文档完成安装。以下是导航相关的额外包：

```bash
# Nav2 导航栈
sudo apt install ros-jazzy-navigation2 ros-jazzy-nav2-bringup

# SLAM 建图
sudo apt install ros-jazzy-slam-toolbox

# 键盘遥控
sudo apt install ros-jazzy-teleop-twist-keyboard

# 双目视觉相关
sudo apt install ros-jazzy-cv-bridge ros-jazzy-tf2-ros
```

### 3.3 Python 虚拟环境与依赖

建议使用 `venv` 隔离项目依赖。由于项目依赖 ROS2 的系统包（如 `rclpy`），创建时需加 `--system-site-packages`：

```bash
cd cafe_service_robot

# 创建虚拟环境（继承系统 ROS2 包）
python3 -m venv venv --system-site-packages

# 激活
source venv/bin/activate

# 安装项目依赖
pip install -r requirements.txt
```

之后每次打开新终端都需要重新激活：`source venv/bin/activate`

依赖包括：`numpy`、`opencv-python`、`onnxruntime`、`pyyaml`、`scipy`、`ultralytics`、`matplotlib`

### 3.4 rabo 仿真环境配置

需要设置以下环境变量（或在 `config.py` 中修改默认值）：

| 环境变量 | 说明 |
|----------|------|
| `RABO_API_HOST` | rabo API 服务地址 |
| `RDTP_USER_SCENE` | 仿真场景 ID |
| `SIM_NAMESPACE` | 仿真命名空间（可选，已有默认值） |

项目根目录的 `config.py` 是**全局配置中心**，所有课程共用。激光雷达话题、相机话题、底盘 ID 等均在此配置：

```python
from config import Config

Config.CHASSIS_ROBOT_ID   # 底盘机器人 ID
Config.LASER_SCAN_TOPIC   # 激光雷达话题
Config.LEFT_CAM_TOPIC     # 左目相机话题
Config.RIGHT_CAM_TOPIC    # 右目相机话题
```

### 3.5 验证环境

确认 ROS2 和 rabo SDK 可用：

```bash
# 验证 ROS2
ros2 topic list

# 验证 Python 环境
python3 -c "import rclpy; import cv2; import numpy; print('OK')"
```

---

## 四、机器人底盘基础

### 4.1 底盘硬件结构

我们使用的机器人是 **Galaxea R1-Lite**，它的移动底盘采用**三轮舵轮结构**：

- 3 个轮组，每个包含一个转向关节和一个驱动轮
- 转向关节：位置控制（决定轮子朝向）
- 驱动轮：速度控制（决定轮子转速）

底盘只提供两种基础运动：

| 运动模式 | API | 说明 |
|----------|-----|------|
| 直行 | `drive(velocity)` | 正值前进，负值后退 |
| 原地旋转 | `spin(angular_velocity)` | 正值顺时针 |

所有运动都内置**梯形加减速**控制（线加速度 0.3 m/s²，角加速度 0.2 rad/s²），不会出现突然启停。

### 4.2 底盘 SDK 快速上手

```python
from rabo_robocap import GalaxeaR1LiteChassis

# 创建底盘实例（sim 模式，连接仿真环境）
base = GalaxeaR1LiteChassis(robot_id='re999...', mode='sim')

# 前进
base.drive(0.3)       # 0.3 m/s 前进

# 后退
base.drive(-0.2)      # 0.2 m/s 后退

# 原地旋转
base.spin(0.3)        # 0.3 rad/s 顺时针

# 停止
base.stop()

# 读取里程计（当前位置）
odom = base.get_odom_data()
if odom:
    pos = odom['position']
    print(f"x={pos['x']:.2f}, y={pos['y']:.2f}")

# 读取 TF 变换
tf = base.get_tf_data()

# 清理退出
base.shutdown()
```

> 详细的底盘 API 文档参见 `mobile_galaxea_r1_lite_chassis.md`。

### 4.3 双模式架构

底盘 SDK 支持两种模式：

| 模式 | 用途 | 差异 |
|------|------|------|
| `sim`（默认） | 仿真环境 | 自动启动服务端节点 + 客户端 |
| `real` | 真实硬件 | 仅创建客户端，连接远程服务端 |

两种模式返回的都是 `SteeringChassisClient`，API 完全一致。开发时用 `sim`，部署到真机时改为 `real` 即可。

---

## 五、开发步骤

### Step 1：SLAM 建图

**目的**：让机器人在仿真环境中边走边构建地图，生成后续导航需要的 2D 栅格地图。

```bash
cd navigation
python3 mapping.py
```

该脚本会依次启动三个组件：

1. **Topic Bridge**：将 rabo 仿真的话题格式桥接为 ROS2 标准格式（激光雷达 → `/scan`，里程计 → `/odom`，TF 变换）
2. **SLAM Toolbox**：接收激光数据和里程计，实时构建栅格地图
3. **Teleop 键盘遥控**：通过键盘控制机器人移动

**操作流程：**

1. 脚本启动后，用键盘遥控机器人遍历整个咖啡厅环境
2. 尽量走遍所有通道和角落，确保地图完整
3. 按 `Ctrl+C` 退出，地图自动保存到 `maps/map.yaml` 和 `maps/map.pgm`

**Topic Bridge 的作用：**

rabo 仿真平台的话题命名和格式与 ROS2 Nav2 期望的不同。Topic Bridge 充当了"翻译器"：

```
rabo 仿真                          ROS2 标准
────────────────────                ────────────────
激光雷达 (自定义话题名) ──→ /scan
底盘 SDK (get_odom_data) ──→ /odom
底盘 SDK (get_odom_data) ──→ /tf (odom→base_link)
                            ──→ /tf_static (base_link→laser_frame)
```

### Step 2：设定导航目标点

**目的**：在地图上标记关键位置（如"吧台"、"1号桌"、"2号桌"），供后续自动导航使用。

```bash
python3 set_goals.py
```

**操作界面：**

```
╔══════════════════════════════════════╗
║      目标位置设定 - 键盘遥控          ║
╠══════════════════════════════════════╣
║  W / S  :  前进 / 后退               ║
║  A / D  :  左转 / 右转               ║
║  Space  :  停止                      ║
║  R      :  记录当前位置为目标点        ║
║  I      :  手动输入目标位置            ║
║  L      :  列出已记录的目标点          ║
║  X      :  删除最后一个目标点          ║
║  Q      :  保存并退出                 ║
╚══════════════════════════════════════╝
```

**操作流程：**

1. 用 W/S/A/D 遥控机器人走到目标位置（如吧台前）
2. 按 `R` 记录当前位置，输入名称（如 "bar"）
3. 继续遥控到下一个位置（如 1 号桌），再次按 `R` 记录
4. 按 `L` 可随时查看已记录的目标点
5. 按 `Q` 保存并退出

目标点保存在 `config/goals.yaml`，格式如下：

```yaml
goals:
- name: bar
  x: 2.550
  y: -3.000
  yaw: 0.0
- name: table_1
  x: 1.200
  y: -1.500
  yaw: 1.5708
```

### Step 3：测试导航

**目的**：验证建图和目标点设定是否正确，让机器人自主导航到指定位置。

```bash
# 列出所有目标点
python3 navigation.py --list

# 导航到指定目标
python3 navigation.py --goal bar

# 按顺序导航所有目标
python3 navigation.py --all
```

也可以使用 `test_nav.py` 进行简单的导航测试：

```bash
python3 test_nav.py
```

---

## 六、项目结构

```
cafe_service_robot/
├── config.py                        # 全局配置中心（所有模块共用）
├── requirements.txt                 # Python 依赖
│
├── navigation/                      # 本课：环境搭建与底盘控制
│   ├── README.md                    #   本教程
│   ├── topic_bridge.py              #   rabo↔ROS2 话题桥接节点
│   ├── mapping.py                   #   SLAM 建图脚本
│   ├── set_goals.py                 #   键盘遥控 + 目标点设定
│   ├── navigator.py                 #   导航能力封装
│   ├── navigation.py                #   导航执行脚本
│   ├── test_nav.py                  #   导航测试
│   ├── mobile_galaxea_r1_lite_chassis.md  # 底盘 API 详细文档
│   └── config/
│       ├── slam_params.yaml         #   SLAM 参数
│       └── nav2_params.yaml         #   Nav2 导航参数
│
├── vision/                          # 双目视觉咖啡杯识别与 3D 定位
├── manipulation/                    # 机械臂抓取与放置
└── integration/                     # 系统集成与对话交互
```

---

## 七、核心概念速览

### 7.1 ROS2 基础

本项目使用 ROS2 作为机器人中间件。你需要了解的核心概念：

| 概念 | 说明 | 类比 |
|------|------|------|
| **Node** | 独立运行的进程 | 微服务 |
| **Topic** | 节点间的消息通道（发布/订阅） | 消息队列 |
| **Service** | 请求-响应通信 | RPC 调用 |
| **Action** | 长时间任务（可取消、有反馈） | 异步任务 |
| **TF** | 坐标系之间的变换关系 | 坐标系转换矩阵 |

### 7.2 坐标系

机器人系统中有多个坐标系，理解它们的关系很重要：

```
map                    # 全局地图坐标系（固定不动）
 └── odom              # 里程计坐标系（累积误差会漂移）
      └── base_link    # 机器人底盘中心
           └── laser_frame  # 激光雷达安装位置
```

- `map → odom`：由 AMCL 定位节点发布，修正里程计漂移
- `odom → base_link`：由里程计发布，表示机器人相对起点的位移
- `base_link → laser_frame`：静态变换，激光雷达安装在底盘前方 30cm、高度 30cm

### 7.3 话题桥接的必要性

rabo 仿真平台有自己的话题命名规则（如 `tp_lid_6cd712...`），而 ROS2 Nav2 导航栈期望标准话题名（如 `/scan`、`/odom`）。`topic_bridge.py` 的作用就是在两者之间做转换，让仿真数据能够无缝接入 ROS2 导航栈。

---

## 八、常见问题

### Q1：建图时地图不完整或有空白区域

- 确保遥控机器人走遍所有区域
- 移动速度不要太快，让激光雷达有足够时间扫描
- 靠近墙壁和障碍物时放慢速度

### Q2：导航时机器人不动或报错

- 检查地图文件是否存在（`maps/map.yaml` 和 `maps/map.pgm`）
- 检查目标点是否在地图的可通行区域内
- 确认 `config.py` 中的话题配置与当前仿真环境匹配

### Q3：底盘 SDK 连接失败

- 确认环境变量 `RABO_API_HOST` 和 `RDTP_USER_SCENE` 已正确设置
- 确认仿真场景正在运行
- 检查网络连接是否正常

### Q4：Topic Bridge 启动后没有数据

- 用 `ros2 topic list` 确认话题是否已发布
- 用 `ros2 topic hz /scan` 检查激光数据频率
- 确认 `Config.LASER_SCAN_TOPIC` 与仿真环境中的实际话题名一致

---

## 九、下一步

完成本课程后，你已经具备了：

- 一个可工作的仿真环境
- 一张咖啡厅的 2D 地图
- 一组标记好的导航目标点
- 对底盘控制和 ROS2 基础的理解

接下来进入 **Vision**，学习双目视觉咖啡杯识别与 3D 定位。
