# Cafe Service Robot - 使用手册

## 概述

本项目提供两个脚本：


| 脚本                | 功能                                                  |
| ------------------- | ----------------------------------------------------- |
| `run_mapping.py`    | SLAM 建图：键盘遥控机器人遍历环境，退出时自动保存地图 |
| `run_navigation.py` | 自主导航：加载已有地图，机器人自主导航到指定目标      |

## 环境要求

```bash
# Nav2 导航栈 + SLAM + 键盘遥控
sudo apt update
sudo apt install ros-jazzy-nav2-bringup ros-jazzy-navigation2 ros-jazzy-slam-toolbox ros-jazzy-teleop-twist-keyboard
```

## 项目结构

```
cafe_service_robot/
├── run_mapping.py                      # 建图脚本
├── run_navigation.py                   # 导航脚本
└── src/cafe_robot_nav/
    ├── scripts/
    │   ├── config.py                   # rabo 话题配置
    │   └── topic_bridge.py             # rabo ↔ Nav2 话题桥接
    ├── config/
    │   ├── nav2_params.yaml            # Nav2 参数
    │   └── slam_toolbox.yaml           # SLAM 参数
    ├── maps_temp/                      # 建图输出 (自动生成)
    │   ├── map.yaml
    │   └── map.pgm
    └── maps/                           # 导航用地图 (手动放入)
        ├── map.yaml
        └── map.pgm
```

## 系统架构

```
                    ┌──────────────────────────┐
                    │      Nav2 导航栈          │
                    │  planner / controller /   │
                    │  behavior / bt_navigator  │
                    └─────────┬────────────────┘
                              │ /nav2_cmd_vel
                              ▼
┌─────────────────────────────────────────────────────────┐
│                    topic_bridge.py                       │
│                                                         │
│  rabo scan topic ──▶ /scan      (重映射 frame_id)     │
│  rabo odom topic ──▶ /odom      (重映射 frame_id)     │
│  rabo TF topic   ──▶ /tf        (过滤 odom→base_link) │
│  /nav2_cmd_vel     ──▶ rabo cmd_vel  (直接转发)       │
│                                                         │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
                 ┌────────────────────────┐
                 │    rabo 仿真环境      │
                 │  DiffDrive 差速驱动插件  │
                 └────────────────────────┘
```

## 操作流程


### 第零步：修改namespace


在rabo中运行仿真，然后在命令行中运行

```bash
ros2 topic list
```

在输出的topic列表中查看 topic的名称，最前面的部分就是namespace

### 第一步：建图

```bash
python3 run_mapping.py
```

脚本会依次启动：

1. **topic_bridge** — 桥接 rabo 话题到 Nav2 标准话题
2. **SLAM Toolbox** — 实时建图
3. **teleop_twist_keyboard** — 键盘遥控（前台）

键盘操作：

```
        i
   j    k    l
        ,

i: 前进    k: 停止    ,: 后退
j: 左转    l: 右转
q/z: 增减最大速度
w/x: 增减线速度
e/c: 增减角速度
```

遥控机器人遍历整个环境后，按 **Ctrl+C** 退出。
地图自动保存到：

```
src/cafe_robot_nav/maps_temp/map.yaml
src/cafe_robot_nav/maps_temp/map.pgm
```

### 第二步：放置地图

将建好的地图文件复制到导航目录：

```bash
cp src/cafe_robot_nav/maps_temp/map.yaml src/cafe_robot_nav/maps/
cp src/cafe_robot_nav/maps_temp/map.pgm  src/cafe_robot_nav/maps/
```

也可以从其他来源手动复制地图文件到 `src/cafe_robot_nav/maps/` 下，
文件名必须为 `map.yaml` 和 `map.pgm`。

### 第三步：导航

```bash
python3 run_navigation.py
```

脚本会依次启动：

1. **topic_bridge** — 桥接 rabo 话题
2. **map_server + AMCL** — 加载地图 + 粒子滤波定位
3. **Nav2 核心节点** — controller, planner, behavior, bt_navigator
4. **lifecycle_manager** — 自动激活所有节点

启动完成后，在另一个终端发送导航目标：

```bash
# 导航到坐标 (1.0, 2.0)
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 1.0, y: 2.0}}}}" \
  --feedback
```

按 **Ctrl+C** 停止所有节点。

## 配置说明

如需修改 rabo 话题名称，编辑 `src/cafe_robot_nav/scripts/config.py`：

```python
class Config:
    LASER_SCAN_TOPIC = ns + 'tp_lid_6cd712582955befae5d716dca82aca8b'
    ODOM_TOPIC       = ns + 'tp_odom_2db583633d0310058a6d9fb04124570f'
    TF_TOPIC         = ns + 'tp_tf'
    CMD_VEL_TOPIC    = ns + 'cmd_vel_diff'
```

命名空间可通过环境变量覆盖：

```bash
export SIM_NAMESPACE="your_namespace"
```

## 调试

```bash
# 检查话题数据
ros2 topic echo /scan --once
ros2 topic echo /odom --once

# 检查 TF
ros2 run tf2_ros tf2_echo odom base_link
ros2 run tf2_ros tf2_echo map odom

# 查看所有话题
ros2 topic list

# RViz 可视化
ros2 run rviz2 rviz2
```
