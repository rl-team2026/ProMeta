# Step 2: 全局配置 config.py

## 学习目标

完成本步骤后，你将理解：
- 为什么要集中管理配置参数
- 如何用 Python 类封装 ROS2 话题名称和机器人参数
- 环境变量覆盖机制的设计方法

---

## 2.1 思路：为什么需要 config.py

在我们的项目中，rabo 仿真的话题名称非常长且包含随机 ID：

```
/gs_7fa85e64b3282adac7e855d4e80ebedb/tp_lid_6cd712582955befae5d716dca82aca8b
```

如果在每个文件里都硬编码这些字符串，会有两个问题：

1. **维护困难**：换一个仿真实例，所有文件都要改
2. **容易出错**：一处改漏就会导致话题连不上

**解决方案**：创建一个配置中心，所有文件从这里导入话题名称。只需改一处即可。

此外，机器人的物理参数（尺寸、速度限制、传感器安装位置）也需要在多处使用——SLAM 配置、Nav2 配置、costmap 参数等。集中管理可以确保一致性。

---

## 2.2 代码编写

创建文件 `src/cafe_robot_nav/scripts/config.py`：

```python
# ============================================================================
# config.py - 全局配置中心
# ============================================================================
#
# 配置优先级：环境变量 > 下方的默认值
#
# 使用方式：
#   from config import Config
#   print(Config.LASER_SCAN_TOPIC)
# ============================================================================

import os
```

### 第一步：定义仿真命名空间

rabo 的每个仿真实例有一个唯一命名空间。我们通过环境变量支持动态切换，同时提供默认值：

```python
# rabo 仿真命名空间
SIM_NAMESPACE = os.environ.get('SIM_NAMESPACE', 'gs_7fa85e64b3282adac7e855d4e80ebedb')

ns = '/' + SIM_NAMESPACE + '/'
```

> **设计要点**：`os.environ.get(key, default)` — 如果设置了环境变量 `SIM_NAMESPACE`，就用它的值；否则用默认值。这样切换仿真实例时，只需设环境变量，不用改代码。

### 第二步：定义配置类

```python
class Config:
    """全局配置类。"""

    # === rabo 仿真话题 ===
    LASER_SCAN_TOPIC = ns + 'tp_lid_6cd712582955befae5d716dca82aca8b'
    ODOM_TOPIC       = ns + 'tp_odom_2db583633d0310058a6d9fb04124570f'
    TF_TOPIC         = ns + 'tp_tf'
    CMD_VEL_TOPIC    = ns + 'cmd_vel_diff'

    # === Frame IDs ===
    rabo_BASE_LINK = "base_link"

    # === 机器人物理参数 ===
    ROBOT_RADIUS = 0.22           # 内切圆半径 (米)
    MAX_LINEAR_SPEED = 0.26       # 最大线速度 (m/s)
    MAX_ANGULAR_SPEED = 1.0       # 最大角速度 (rad/s)

    # === 激光雷达参数 ===
    LASER_MAX_RANGE = 100.0       # 最大探测距离 (米)
    LASER_X = 0.3                 # 安装位置: 前方 30cm
    LASER_Y = 0.0
    LASER_Z = 0.3                 # 安装位置: 高度 30cm
```

### 完整文件

将以上内容合并为完整的 `config.py`：

```python
# ============================================================================
# config.py - 全局配置中心
# ============================================================================
#
# 配置优先级：环境变量 > 下方的默认值
#
# 使用方式：
#   from config import Config
#   print(Config.LASER_SCAN_TOPIC)
# ============================================================================

import os

# rabo 仿真命名空间
SIM_NAMESPACE = os.environ.get('SIM_NAMESPACE', 'gs_7fa85e64b3282adac7e855d4e80ebedb')

ns = '/' + SIM_NAMESPACE + '/'


class Config:
    """全局配置类。"""

    # === rabo 仿真话题 ===
    LASER_SCAN_TOPIC = ns + 'tp_lid_6cd712582955befae5d716dca82aca8b'
    ODOM_TOPIC       = ns + 'tp_odom_2db583633d0310058a6d9fb04124570f'
    TF_TOPIC         = ns + 'tp_tf'
    CMD_VEL_TOPIC    = ns + 'cmd_vel_diff'

    # === Frame IDs ===
    rabo_BASE_LINK = "base_link"

    # === 机器人物理参数 ===
    ROBOT_RADIUS = 0.22           # 内切圆半径 (米)
    MAX_LINEAR_SPEED = 0.26       # 最大线速度 (m/s)
    MAX_ANGULAR_SPEED = 1.0       # 最大角速度 (rad/s)

    # === 激光雷达参数 ===
    LASER_MAX_RANGE = 100.0       # 最大探测距离 (米)
    LASER_X = 0.3                 # 安装位置: 前方 30cm
    LASER_Y = 0.0
    LASER_Z = 0.3                 # 安装位置: 高度 30cm
```

---

## 2.3 参数说明

### 话题名称

| 参数 | 值 | 说明 |
|------|----|------|
| `LASER_SCAN_TOPIC` | `/{ns}/tp_lid_xxx` | 激光雷达原始数据 |
| `ODOM_TOPIC` | `/{ns}/tp_odom_xxx` | 里程计数据 |
| `TF_TOPIC` | `/{ns}/tp_tf` | TF 坐标变换 |
| `CMD_VEL_TOPIC` | `/{ns}/cmd_vel_diff` | 差速驱动速度命令 |

### 物理参数

| 参数 | 值 | 用途 |
|------|----|------|
| `ROBOT_RADIUS` | 0.22m | costmap 避障半径 |
| `MAX_LINEAR_SPEED` | 0.26 m/s | 速度限制 |
| `MAX_ANGULAR_SPEED` | 1.0 rad/s | 转弯速度限制 |
| `LASER_MAX_RANGE` | 100.0m | 激光最大探测距离 |
| `LASER_X/Y/Z` | 0.3/0.0/0.3m | 激光雷达在机器人上的安装位置 |

> **注意**：话题名中的随机 ID（如 `tp_lid_6cd712...`）是 rabo 为每种传感器生成的唯一标识，你需要根据自己的仿真实例替换。

---

## 2.4 如何获取你的话题名称

如果你的仿真实例命名空间不同，按以下步骤获取：

```bash
# 列出所有话题
ros2 topic list

# 找到 rabo 相关话题，通常以 /gs_ 开头
ros2 topic list | grep gs_

# 验证话题类型
ros2 topic info /gs_xxx/tp_lid_xxx
# 应显示: Type: sensor_msgs/msg/LaserScan

ros2 topic info /gs_xxx/tp_odom_xxx
# 应显示: Type: nav_msgs/msg/Odometry
```

将获取到的命名空间和话题 ID 填入 `config.py`。

---

## 2.5 验证

```bash
# 进入 Python 交互环境测试
cd src/cafe_robot_nav/scripts
python3 -c "
from config import Config
print('Laser:', Config.LASER_SCAN_TOPIC)
print('Odom:', Config.ODOM_TOPIC)
print('TF:', Config.TF_TOPIC)
print('Cmd:', Config.CMD_VEL_TOPIC)
print('Radius:', Config.ROBOT_RADIUS)
"
```

预期输出：

```
Laser: /gs_7fa85e64b3282adac7e855d4e80ebedb/tp_lid_6cd712582955befae5d716dca82aca8b
Odom: /gs_7fa85e64b3282adac7e855d4e80ebedb/tp_odom_2db583633d0310058a6d9fb04124570f
TF: /gs_7fa85e64b3282adac7e855d4e80ebedb/tp_tf
Cmd: /gs_7fa85e64b3282adac7e855d4e80ebedb/cmd_vel_diff
Radius: 0.22
```

也可以用环境变量覆盖命名空间：

```bash
SIM_NAMESPACE=my_custom_ns python3 -c "
from config import Config
print(Config.LASER_SCAN_TOPIC)
"
# 输出: /my_custom_ns/tp_lid_6cd712582955befae5d716dca82aca8b
```

---

## 本步总结

| 要点 | 说明 |
|------|------|
| 配置集中化 | 所有话题名和参数在一个文件管理 |
| 环境变量支持 | 切换仿真实例不需要改代码 |
| 类属性方式 | 通过 `Config.XXX` 访问，无需实例化 |

**下一步**：编写 `topic_bridge.py`，将 rabo 仿真话题桥接到 Nav2 标准话题。
