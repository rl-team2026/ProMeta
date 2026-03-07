# Step 8: 多目标导航 run_goals.py

## 学习目标

完成本步骤后，你将能够：
- 理解 ROS2 Action 通信机制
- 使用 BasicNavigator API 发送导航目标
- 动态设置 AMCL 初始位姿（适配不固定启动位置）
- 实现多目标循环导航
- 完成整个系统的端到端测试

---

## 8.1 思路：ROS2 Action 通信

导航使用 **Action** 通信模式，它与 Topic 和 Service 的区别：

| 模式 | 特点 | 适用场景 |
|------|------|----------|
| **Topic** | 单向、连续流 | 传感器数据、TF |
| **Service** | 请求-响应、同步 | 参数查询、地图保存 |
| **Action** | 请求-反馈-结果、异步 | 导航、建图等长时间任务 |

Action 通信的三个阶段：

```
Client                              Server
  │                                    │
  │──── Goal Request ────────────────→ │  1. 发送目标
  │                                    │
  │←──── Goal Accepted ───────────────│  2. 服务端接受
  │                                    │
  │←──── Feedback (周期性) ───────────│  3. 执行中反馈
  │←──── Feedback ────────────────────│     (距离、位姿等)
  │←──── Feedback ────────────────────│
  │                                    │
  │←──── Result ──────────────────────│  4. 执行完成
  │                                    │     (SUCCEEDED/FAILED/CANCELED)
```

Nav2 提供的 Action：
- `/navigate_to_pose` — 导航到单个目标点
- `/navigate_through_poses` — 穿越多个途经点

---

## 8.2 BasicNavigator API

`nav2_simple_commander` 包提供了 `BasicNavigator` 类，封装了 Action 通信细节：

```python
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
```

常用方法：

| 方法 | 说明 |
|------|------|
| `waitUntilNav2Active()` | 等待 Nav2 所有节点就绪 |
| `goToPose(pose)` | 发送单个导航目标 |
| `isTaskComplete()` | 检查导航是否完成 |
| `getFeedback()` | 获取实时反馈（位置、剩余距离） |
| `getResult()` | 获取最终结果 |
| `setInitialPose(pose)` | 设置 AMCL 初始位姿 |
| `cancelTask()` | 取消当前导航 |

TaskResult 枚举值：

| 值 | 说明 |
|----|------|
| `TaskResult.SUCCEEDED` | 成功到达目标 |
| `TaskResult.FAILED` | 导航失败（无法规划路径等） |
| `TaskResult.CANCELED` | 被取消 |

---

## 8.3 代码编写

创建文件 `run_goals.py`（项目根目录）。

### 第一步：导入和目标定义

```python
#!/usr/bin/env python3
"""
run_goals.py - 依次发送多个导航目标
"""

import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
```

> 除了 `PoseStamped`，还导入了 `Odometry` 和 `PoseWithCovarianceStamped`，用于从 odom 读取当前位置并设置 AMCL 初始位姿。

定义目标位置列表：

```python
# ============================================================================
# 目标位置列表: (x, y, yaw)
# ============================================================================
GOALS = [
    (1.0, -2.0, 0.0),       # 目标1: 向前走
    (2.0, -5.0, 1.57),      # 目标2: 到达后朝左 (90°)
    (2.0, -7.0, 0.0),       # 目标3: 继续前进
]
```

每个目标是一个三元组 `(x, y, yaw)`：
- `x, y`：地图坐标系下的位置（米）
- `yaw`：到达目标后的朝向（弧度），0 = 朝 x 正方向，1.57 ≈ π/2 = 朝 y 正方向

> **如何确定目标坐标？** 在建图时记录机器人到达各位置的里程计值，或者从地图图片中估算。

### 第二步：构造 PoseStamped 消息

```python
def create_pose(navigator, x, y, yaw):
    """构造 PoseStamped 消息。"""
    pose = PoseStamped()
    pose.header.frame_id = 'map'
    pose.header.stamp = navigator.get_clock().now().to_msg()
    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)
    pose.pose.orientation.z = math.sin(yaw / 2.0)
    pose.pose.orientation.w = math.cos(yaw / 2.0)
    return pose
```

**朝向转换**：ROS2 使用四元数 (quaternion) 表示方向，不是欧拉角。对于 2D 导航（只有 yaw 旋转），转换公式为：

```
orientation.z = sin(yaw / 2)
orientation.w = cos(yaw / 2)
```

其中 `orientation.x` 和 `orientation.y` 默认为 0（不绕 x、y 轴旋转）。

### 第三步：自动设置初始位姿

因为机器人启动位置不固定，我们不能在配置文件中写死初始位姿。需要在启动时从 `/odom` 读取当前位置，动态告诉 AMCL：

```python
def get_current_odom(navigator, timeout=10.0):
    """从 /odom 话题获取机器人当前位置。"""
    odom_msg = None

    def odom_cb(msg):
        nonlocal odom_msg
        odom_msg = msg

    sub = navigator.create_subscription(Odometry, '/odom', odom_cb, 10)
    start = time.time()
    while odom_msg is None and (time.time() - start) < timeout:
        rclpy.spin_once(navigator, timeout_sec=0.5)
    navigator.destroy_subscription(sub)
    return odom_msg


def set_initial_pose_from_odom(navigator):
    """用当前 odom 位置设置 AMCL 初始位姿。"""
    print('Reading current odom position...')
    odom = get_current_odom(navigator)
    if odom is None:
        print('WARNING: Could not read /odom, skipping initial pose.')
        return

    x = odom.pose.pose.position.x
    y = odom.pose.pose.position.y
    oz = odom.pose.pose.orientation.z
    ow = odom.pose.pose.orientation.w
    print(f'  Odom position: ({x:.2f}, {y:.2f})')

    init_pose = PoseStamped()
    init_pose.header.frame_id = 'map'
    init_pose.header.stamp = navigator.get_clock().now().to_msg()
    init_pose.pose.position.x = x
    init_pose.pose.position.y = y
    init_pose.pose.orientation.z = oz
    init_pose.pose.orientation.w = ow
    navigator.setInitialPose(init_pose)
    # 等待 AMCL 收敛
    time.sleep(3)
```

**为什么需要这一步？** 如果 AMCL 的初始位姿与机器人实际位置偏差太大，costmap 会认为机器人在障碍物内（"Start occupied"），所有导航目标都会立即失败。

### 第四步：主函数

```python
def main():
    rclpy.init()
    navigator = BasicNavigator()

    # 用当前 odom 位置设置 AMCL 初始位姿
    set_initial_pose_from_odom(navigator)

    # 等待 Nav2 完全就绪
    print('Waiting for Nav2 to be fully active...')
    navigator.waitUntilNav2Active()
    print('Nav2 is ready!\n')
```

`waitUntilNav2Active()` 会阻塞直到：
- AMCL 初始定位完成
- Costmap 加载地图完毕
- 所有 Nav2 节点处于 active 状态

### 第五步：导航循环

```python
    for i, (x, y, yaw) in enumerate(GOALS):
        print(f'[{i + 1}/{len(GOALS)}] Navigating to ({x}, {y}, yaw={yaw:.2f}) ...')

        goal_pose = create_pose(navigator, x, y, yaw)
        navigator.goToPose(goal_pose)

        while not navigator.isTaskComplete():
            feedback = navigator.getFeedback()
            if feedback:
                pos = feedback.current_pose.pose.position
                dist = feedback.distance_remaining
                print(f'  Position: ({pos.x:.2f}, {pos.y:.2f}), '
                      f'remaining: {dist:.2f}m')
            time.sleep(2)

        result = navigator.getResult()
        if result == TaskResult.SUCCEEDED:
            print(f'  Goal {i + 1} succeeded!\n')
        elif result == TaskResult.CANCELED:
            print(f'  Goal {i + 1} was canceled.\n')
        elif result == TaskResult.FAILED:
            print(f'  Goal {i + 1} failed.\n')

    print('All goals finished!')
    rclpy.shutdown()
```

**导航循环逻辑**：

```
对于每个目标:
  1. goToPose(目标)         ← 发送导航请求
  2. while 未完成:
       获取反馈              ← 打印当前位置和剩余距离
       sleep(2)              ← 每 2 秒查询一次
  3. 获取结果                ← SUCCEEDED / FAILED / CANCELED
```

### 完整文件

```python
#!/usr/bin/env python3
"""
run_goals.py - 依次发送多个导航目标
============================================================================

使用:
  python3 run_goals.py

前置条件:
  run_navigation.py 已在另一个终端运行且就绪。

修改 GOALS 列表即可自定义目标序列，每个元素为 (x, y, yaw) :
  x, y  — 地图坐标 (米)
  yaw   — 到达后朝向 (弧度), 0 = 朝 x 正方向
============================================================================
"""

import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

# ============================================================================
# 目标位置列表: (x, y, yaw)
# ============================================================================
GOALS = [
    (1.0, -2.0, 0.0),
    (2.0, -5.0, 1.57),
    (2.0, -7.0, 0.0),
]


def create_pose(navigator, x, y, yaw):
    """构造 PoseStamped 消息。"""
    pose = PoseStamped()
    pose.header.frame_id = 'map'
    pose.header.stamp = navigator.get_clock().now().to_msg()
    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)
    pose.pose.orientation.z = math.sin(yaw / 2.0)
    pose.pose.orientation.w = math.cos(yaw / 2.0)
    return pose


def get_current_odom(navigator, timeout=10.0):
    """从 /odom 话题获取机器人当前位置。"""
    odom_msg = None

    def odom_cb(msg):
        nonlocal odom_msg
        odom_msg = msg

    sub = navigator.create_subscription(Odometry, '/odom', odom_cb, 10)
    start = time.time()
    while odom_msg is None and (time.time() - start) < timeout:
        rclpy.spin_once(navigator, timeout_sec=0.5)
    navigator.destroy_subscription(sub)
    return odom_msg


def set_initial_pose_from_odom(navigator):
    """用当前 odom 位置设置 AMCL 初始位姿。"""
    print('Reading current odom position...')
    odom = get_current_odom(navigator)
    if odom is None:
        print('WARNING: Could not read /odom, skipping initial pose.')
        return

    x = odom.pose.pose.position.x
    y = odom.pose.pose.position.y
    oz = odom.pose.pose.orientation.z
    ow = odom.pose.pose.orientation.w
    print(f'  Odom position: ({x:.2f}, {y:.2f})')

    init_pose = PoseStamped()
    init_pose.header.frame_id = 'map'
    init_pose.header.stamp = navigator.get_clock().now().to_msg()
    init_pose.pose.position.x = x
    init_pose.pose.position.y = y
    init_pose.pose.orientation.z = oz
    init_pose.pose.orientation.w = ow
    navigator.setInitialPose(init_pose)
    # 等待 AMCL 收敛
    time.sleep(3)


def main():
    rclpy.init()
    navigator = BasicNavigator()

    # 用当前 odom 位置设置 AMCL 初始位姿
    set_initial_pose_from_odom(navigator)

    # 等待 Nav2 完全就绪 (AMCL 定位完成、costmap 加载地图、所有节点 active)
    print('Waiting for Nav2 to be fully active...')
    navigator.waitUntilNav2Active()
    print('Nav2 is ready!\n')

    for i, (x, y, yaw) in enumerate(GOALS):
        print(f'[{i + 1}/{len(GOALS)}] Navigating to ({x}, {y}, yaw={yaw:.2f}) ...')

        goal_pose = create_pose(navigator, x, y, yaw)
        navigator.goToPose(goal_pose)

        while not navigator.isTaskComplete():
            feedback = navigator.getFeedback()
            if feedback:
                pos = feedback.current_pose.pose.position
                dist = feedback.distance_remaining
                print(f'  Position: ({pos.x:.2f}, {pos.y:.2f}), '
                      f'remaining: {dist:.2f}m')
            time.sleep(2)

        result = navigator.getResult()
        if result == TaskResult.SUCCEEDED:
            print(f'  Goal {i + 1} succeeded!\n')
        elif result == TaskResult.CANCELED:
            print(f'  Goal {i + 1} was canceled.\n')
        elif result == TaskResult.FAILED:
            print(f'  Goal {i + 1} failed.\n')

    print('All goals finished!')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
```

---

## 8.4 实操：完整系统测试

### 运行步骤

需要两个终端：

**终端 1：启动导航系统**

```bash
cd cafe_service_robot
python3 run_navigation.py
# 等待显示 "Nav2 导航已就绪!"
```

**终端 2：发送多目标导航**

```bash
cd cafe_service_robot
python3 run_goals.py
```

### 预期输出

```
Reading current odom position...
  Odom position: (0.50, -7.00)
Waiting for Nav2 to be fully active...
Nav2 is ready!

[1/3] Navigating to (1.0, -2.0, yaw=0.00) ...
  Position: (0.12, -0.34), remaining: 2.15m
  Position: (0.45, -0.89), remaining: 1.52m
  Position: (0.78, -1.45), remaining: 0.87m
  Position: (0.95, -1.88), remaining: 0.22m
  Goal 1 succeeded!

[2/3] Navigating to (2.0, -5.0, yaw=1.57) ...
  Position: (1.02, -2.15), remaining: 3.01m
  ...
  Goal 2 succeeded!

[3/3] Navigating to (2.0, -7.0, yaw=0.00) ...
  ...
  Goal 3 succeeded!

All goals finished!
```

---

## 8.5 自定义目标

### 如何确定目标坐标

方法 1：从建图时的 odom 读取

```bash
# 在建图时，将机器人遥控到目标位置
ros2 topic echo /odom --once | grep -A3 position
# 记录 x, y 值
```

方法 2：从地图文件计算

查看 `map.yaml` 中的 `origin` 和 `resolution`：

```yaml
resolution: 0.050000
origin: [-5.0, -10.0, 0.0]
```

地图坐标 = `origin + pixel_position * resolution`

### 修改目标列表

编辑 `run_goals.py` 中的 `GOALS` 列表：

```python
GOALS = [
    (0.0, 0.0, 0.0),        # 起点 (原点)
    (3.0, -1.0, 0.0),       # 餐桌 A
    (5.0, -3.0, 1.57),      # 餐桌 B
    (2.0, -5.0, 3.14),      # 餐桌 C
    (0.0, 0.0, 0.0),        # 回到起点
]
```

---

## 8.6 验证

### 系统状态检查

```bash
# 确认所有节点在运行
ros2 node list | wc -l
# 应该至少有 8 个节点

# 确认 navigate_to_pose action 可用
ros2 action list
# /navigate_to_pose

# 查看 AMCL 粒子状态
ros2 topic echo /particle_cloud --once | head -5
# 确认有粒子数据

# 查看 TF 树
ros2 run tf2_tools view_frames
# 确认 map → odom → base_link 完整链路
```

### 实时监控导航

```bash
# 查看当前导航目标
ros2 topic echo /goal_pose --once

# 查看规划的全局路径
ros2 topic echo /plan --once | head -10

# 查看速度命令
ros2 topic echo /nav2_cmd_vel
```

---

## 8.7 参数调优建议

完成端到端测试后，如果遇到问题，可以针对性调优：

### 速度调优

| 问题 | 文件 | 参数 | 调整 |
|------|------|------|------|
| 导航太慢 | nav2_params.yaml | `max_vel_x` | 逐步增大 (0.15, 0.20) |
| 转弯太慢 | nav2_params.yaml | `max_vel_theta` | 逐步增大 (0.20, 0.30) |
| 加速太猛 | nav2_params.yaml | `acc_lim_x` | 减小 (1.5, 1.0) |

### 精度调优

| 问题 | 文件 | 参数 | 调整 |
|------|------|------|------|
| 停不准 | nav2_params.yaml | `xy_goal_tolerance` | 减小 (0.05) |
| 朝向不对 | nav2_params.yaml | `yaw_goal_tolerance` | 减小 (0.1) |
| 定位漂移 | nav2_params.yaml | `max_particles` | 增大 (3000, 5000) |

### 安全性调优

| 问题 | 文件 | 参数 | 调整 |
|------|------|------|------|
| 撞障碍物 | nav2_params.yaml | `inflation_radius` | 增大 (1.0, 1.2) |
| 路径太贴墙 | nav2_params.yaml | `cost_penalty` | 增大 (3.0, 4.0) |
| 频繁误判卡住 | nav2_params.yaml | `movement_time_allowance` | 增大 (30.0) |

---

## 8.8 进阶练习

1. **循环巡航**：修改 `run_goals.py`，让机器人循环往返于多个目标点
2. **动态避障**：在导航过程中手动放置障碍物，观察重规划行为
3. **路径穿越**：使用 `navigator.goThroughPoses()` 一次发送多个途经点

---

## 本步总结

| 要点 | 说明 |
|------|------|
| Action 通信 | 请求 → 反馈 → 结果 的异步模式 |
| BasicNavigator | Nav2 的 Python 高层 API |
| 动态初始位姿 | 从 `/odom` 读取位置，调用 `setInitialPose()` |
| 四元数 | `z = sin(yaw/2), w = cos(yaw/2)` |
| 多目标 | 循环调用 goToPose，逐个完成 |

---

## 全教程总结

恭喜你完成了从零开始的 SLAM 导航开发！回顾整个流程：

```
Step 1: 理解架构          → 系统设计 ✓
Step 2: config.py         → 配置管理 ✓
Step 3: topic_bridge.py   → 数据桥接 ✓
Step 4: slam_toolbox.yaml → SLAM 配置 ✓
Step 5: run_mapping.py    → 建图脚本 ✓
Step 6: nav2_params.yaml  → Nav2 配置 ✓
Step 7: run_navigation.py → 导航脚本 ✓
Step 8: run_goals.py      → 多目标导航 ✓
```

你已经掌握了：
- ROS2 话题、TF、Action 通信
- SLAM 建图与地图保存
- Nav2 导航栈的配置和使用
- Python 编排多节点启动
- Lifecycle 生命周期管理
- 多目标自主导航
