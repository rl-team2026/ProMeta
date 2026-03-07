# Step 1: 项目概述与环境准备

## 学习目标

完成本步骤后，你将理解：
- 整个系统的架构和数据流
- ROS2 导航中的坐标系关系
- rabo 仿真提供的 4 条数据通道
- 项目的目录结构

---

## 1.1 系统架构

我们的目标是让一台咖啡厅服务机器人能够**自主建图**并**在地图上导航到指定位置**。

整个系统分为三层：

```
┌─────────────────────────────────────────────────────────┐
│                    用户层 (你写的代码)                      │
│   run_mapping.py  /  run_navigation.py  /  run_goals.py  │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                   Nav2 导航栈                             │
│   SLAM Toolbox / AMCL / Planner / Controller / Costmap   │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                 话题桥接 (topic_bridge.py)                 │
│   时间戳改写 + Frame ID 映射 + TF 过滤                     │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                 rabo 仿真环境                             │
│   激光雷达 / 里程计 / TF / 速度控制                        │
└─────────────────────────────────────────────────────────┘
```

**关键设计**：rabo 仿真使用自定义话题名称和命名空间，无法被 Nav2 直接识别。`topic_bridge.py` 作为中间层，将 rabo 数据转换为 Nav2 标准格式。

---

## 1.2 TF 坐标系关系

ROS2 导航系统依赖一套标准的坐标系 (TF tree)：

```
map          ← 全局地图坐标系 (固定不动)
 └── odom    ← 里程计坐标系 (短期精确，会漂移)
      └── base_link  ← 机器人本体坐标系 (跟随机器人移动)
```

| 坐标变换 | 提供者 | 说明 |
|----------|--------|------|
| `map → odom` | SLAM Toolbox (建图时) 或 AMCL (导航时) | 修正里程计漂移 |
| `odom → base_link` | rabo 仿真 (经 topic_bridge 转发) | 机器人实时位姿 |

> **为什么需要两级坐标？** `odom → base_link` 短期内非常平滑，适合局部控制；`map → odom` 通过地图匹配纠正累积漂移，确保长期精度。

---

## 1.3 四条数据流

rabo 仿真通过 4 个 ROS2 话题与外部通信：

| # | 数据 | rabo 话题 (原始) | 桥接后话题 (标准) | 方向 | 消息类型 |
|---|------|------------------|-------------------|------|----------|
| 1 | 激光雷达 | `/{ns}/tp_lid_xxx` | `/scan` | rabo → Nav2 | `sensor_msgs/LaserScan` |
| 2 | 里程计 | `/{ns}/tp_odom_xxx` | `/odom` | rabo → Nav2 | `nav_msgs/Odometry` |
| 3 | TF 变换 | `/{ns}/tp_tf` | `/tf` | rabo → Nav2 | `tf2_msgs/TFMessage` |
| 4 | 速度命令 | `/{ns}/cmd_vel_diff` | `/nav2_cmd_vel` | Nav2 → rabo | `geometry_msgs/Twist` |

其中 `{ns}` 是 rabo 的仿真命名空间，形如 `gs_7fa85e64b3282adac7e855d4e80ebedb`。

> **为什么话题名这么长？** rabo 为每个仿真实例生成唯一 ID，避免多实例冲突。这也是我们需要桥接的原因之一。

---

## 1.4 创建项目目录结构

打开终端，在你的工作目录下创建以下结构：

```bash
mkdir -p cafe_service_robot/src/cafe_robot_nav/scripts
mkdir -p cafe_service_robot/src/cafe_robot_nav/config
mkdir -p cafe_service_robot/src/cafe_robot_nav/maps
```

最终目录结构：

```
cafe_service_robot/
├── run_mapping.py              # Step 5: 建图脚本
├── run_navigation.py           # Step 7: 导航脚本
├── run_goals.py                # Step 8: 多目标导航
└── src/
    └── cafe_robot_nav/
        ├── scripts/
        │   ├── config.py       # Step 2: 全局配置
        │   └── topic_bridge.py # Step 3: 话题桥接
        ├── config/
        │   ├── slam_toolbox.yaml   # Step 4: SLAM 参数
        │   └── nav2_params.yaml    # Step 6: Nav2 参数
        └── maps/
            ├── map.yaml        # 建图后生成
            └── map.pgm         # 建图后生成
```

---

## 1.5 安装 ROS2 依赖包

确保以下 ROS2 包已安装（Ubuntu 下使用 apt）：

```bash
# Nav2 导航栈
sudo apt install ros-${ROS_DISTRO}-navigation2
sudo apt install ros-${ROS_DISTRO}-nav2-bringup

# SLAM 建图
sudo apt install ros-${ROS_DISTRO}-slam-toolbox

# 键盘遥控
sudo apt install ros-${ROS_DISTRO}-teleop-twist-keyboard

# Nav2 Simple Commander (Python API)
sudo apt install ros-${ROS_DISTRO}-nav2-simple-commander
```

验证安装：

```bash
# 检查 Nav2 包
ros2 pkg list | grep nav2

# 检查 SLAM Toolbox
ros2 pkg list | grep slam_toolbox

# 检查 teleop
ros2 pkg list | grep teleop
```

---

## 1.6 验证 rabo 仿真

确认 rabo 仿真已启动，且 4 条话题可用：

```bash
# 列出所有话题，过滤仿真命名空间
ros2 topic list | grep gs_

# 应该看到类似:
# /gs_xxx/tp_lid_xxx      (激光雷达)
# /gs_xxx/tp_odom_xxx     (里程计)
# /gs_xxx/tp_tf           (TF)
# /gs_xxx/cmd_vel_diff    (速度命令)
```

查看激光雷达数据是否正常：

```bash
# 查看一条消息 (按 Ctrl+C 退出)
ros2 topic echo /gs_xxx/tp_lid_xxx --once
```

> **注意**：将 `gs_xxx` 替换为你实际看到的命名空间。这个命名空间将在下一步写入 `config.py`。

---

## 本步总结

| 概念 | 说明 |
|------|------|
| 三层架构 | rabo 仿真 → topic_bridge → Nav2 导航栈 |
| TF 树 | `map → odom → base_link` |
| 4 条数据流 | 激光、里程计、TF、速度命令 |
| 项目目录 | scripts / config / maps |

**下一步**：编写 `config.py`，集中管理所有话题名称和机器人参数。
