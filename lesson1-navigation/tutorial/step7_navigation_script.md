# Step 7: 导航脚本 run_navigation.py

## 学习目标

完成本步骤后，你将能够：
- 理解 Nav2 各节点的启动顺序和依赖关系
- 使用 lifecycle_manager 统一管理节点生命周期
- 处理残留进程和信号清理
- 启动完整的自主导航系统

---

## 7.1 思路：6 个 Nav2 节点的启动

导航系统需要启动 6 个核心 Nav2 节点 + 1 个 topic_bridge：

```
启动顺序:

[0] 清理残留进程
         │
[1] topic_bridge.py        → 桥接 rabo 话题
         │
[2] 并行启动 6 个 Nav2 节点:
    ├── map_server           → 加载静态地图
    ├── amcl                 → 粒子滤波定位
    ├── controller_server    → 局部轨迹跟踪
    ├── planner_server       → 全局路径规划
    ├── behavior_server      → 恢复行为
    └── bt_navigator         → 行为树协调
         │
[3] 等待所有节点出现
         │
[4] lifecycle_manager       → 统一 configure + activate 所有节点
         │
[✓] 导航就绪
```

### 为什么要清理残留进程？

如果上一次运行异常退出（例如直接关终端），Nav2 节点可能还在后台运行。这些残留进程会占用 action server 名称，导致新启动的节点无法注册。

### lifecycle_manager 的作用

手动对 6 个节点逐一 `configure` → `activate` 很繁琐且顺序容易出错。Nav2 提供了 `lifecycle_manager` 节点，设置 `autostart: true` 后自动完成：

```python
launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
        '--ros-args',
        '-p', 'autostart:=true',
        '-p', f'node_names:={node_names_str}',
        '-p', 'bond_timeout:=0.0'])
```

| 参数 | 说明 |
|------|------|
| `autostart: true` | 自动将所有节点从 unconfigured → active |
| `node_names` | 要管理的节点列表 |
| `bond_timeout: 0.0` | 禁用 bond 心跳检测（简化部署） |

---

## 7.2 代码编写

创建文件 `run_navigation.py`（项目根目录）。

### 第一步：导入和路径常量

```python
#!/usr/bin/env python3
"""
run_navigation.py - 自主导航脚本
"""

import os
import signal
import subprocess
import sys
import time

# ============================================================================
# 路径常量
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'scripts')
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'config')
NAV2_PARAMS = os.path.join(CONFIG_DIR, 'nav2_params.yaml')
MAP_FILE = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'maps', 'map.yaml')
```

### 第二步：进程管理函数

```python
# 需要清理的 Nav2 进程名
NAV2_PROCESS_NAMES = [
    'controller_server', 'planner_server', 'behavior_server',
    'bt_navigator', 'map_server', 'amcl', 'lifecycle_manager',
]

processes = []


def cleanup(signum=None, frame=None):
    print('\nStopping all nodes...')
    for p in reversed(processes):
        try:
            p.terminate()
        except Exception:
            pass
    for p in processes:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
    print('Done.')
    sys.exit(0)


def kill_existing_nav2():
    """杀掉所有残留的 Nav2 进程，避免重复 action server。"""
    for name in NAV2_PROCESS_NAMES:
        subprocess.run(['pkill', '-f', name],
                       capture_output=True)
    time.sleep(2)
```

注意 `cleanup` 函数接受 `signum` 和 `frame` 参数——它会被注册为信号处理器：

```python
signal.signal(signal.SIGINT, cleanup)    # Ctrl+C
signal.signal(signal.SIGTERM, cleanup)   # kill 命令
```

### 第三步：辅助函数

```python
def launch(cmd, **kwargs):
    p = subprocess.Popen(cmd, **kwargs)
    processes.append(p)
    return p


def wait_for_node(node_name, timeout=30):
    """等待节点出现在 ROS2 graph 中。"""
    for _ in range(timeout):
        r = subprocess.run(['ros2', 'node', 'list'],
                           capture_output=True, text=True)
        if node_name in r.stdout:
            return True
        time.sleep(1)
    print(f'  WARNING: node {node_name} not found after {timeout}s')
    return False
```

`wait_for_node` 轮询 `ros2 node list`，确认节点已注册到 ROS2 graph 中。这比单纯 `time.sleep` 更可靠。

### 第四步：主函数

```python
def main():
    if not os.path.exists(MAP_FILE):
        print(f'ERROR: 地图文件不存在: {MAP_FILE}')
        print(f'请先建图: python3 run_mapping.py')
        print(f'或手动复制到: {os.path.dirname(MAP_FILE)}/')
        sys.exit(1)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print('============================================')
    print('Nav2 自主导航')
    print(f'地图: {MAP_FILE}')
    print('============================================')
```

**Step 0: 清理残留进程**

```python
    print('\n[0/4] Killing leftover Nav2 processes...')
    kill_existing_nav2()
```

**Step 1: 启动 topic_bridge**

```python
    print('[1/4] Starting Topic Bridge...')
    launch([sys.executable, 'topic_bridge.py'], cwd=SCRIPTS_DIR)
    time.sleep(3)
```

**Step 2: 启动所有 Nav2 节点**

```python
    print('[2/4] Launching all Nav2 nodes...')

    launch(['ros2', 'run', 'nav2_map_server', 'map_server',
            '--ros-args', '-p', f'yaml_filename:={MAP_FILE}'])

    launch(['ros2', 'run', 'nav2_amcl', 'amcl',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_controller', 'controller_server',
            '--ros-args', '--params-file', NAV2_PARAMS,
            '-r', 'cmd_vel:=/nav2_cmd_vel'])

    launch(['ros2', 'run', 'nav2_planner', 'planner_server',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_behaviors', 'behavior_server',
            '--ros-args', '--params-file', NAV2_PARAMS,
            '-r', 'cmd_vel:=/nav2_cmd_vel'])

    launch(['ros2', 'run', 'nav2_bt_navigator', 'bt_navigator',
            '--ros-args', '--params-file', NAV2_PARAMS])
```

注意两个关键 remap：
- `controller_server` 的 `cmd_vel:=/nav2_cmd_vel` — 速度命令输出到 `/nav2_cmd_vel`，由 topic_bridge 转发到 rabo
- `behavior_server` 同理——恢复行为（旋转、后退）也需要通过 topic_bridge

**Step 3: 等待所有节点**

```python
    print('[3/4] Waiting for all nodes...')
    all_nodes = [
        'map_server', 'amcl', 'controller_server',
        'planner_server', 'behavior_server', 'bt_navigator',
    ]
    for name in all_nodes:
        wait_for_node(f'/{name}')
        print(f'  /{name} ready')
```

**Step 4: lifecycle_manager 统一激活**

```python
    print('[4/4] Starting lifecycle_manager (autostart)...')
    node_names_str = str(all_nodes)
    launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-p', 'autostart:=true',
            '-p', f'node_names:={node_names_str}',
            '-p', 'bond_timeout:=0.0'])

    wait_for_node('/lifecycle_manager')
    time.sleep(10)
```

`time.sleep(10)` 等待 lifecycle_manager 完成所有节点的 configure + activate。这个过程涉及加载地图、初始化 AMCL 粒子等，需要一些时间。

**完成 + 主循环**

```python
    print('\n============================================')
    print('Nav2 导航已就绪!')
    print('============================================')
    print()
    print('发送导航目标:')
    print('  ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \\')
    print("    \"{pose: {header: {frame_id: 'map'}, "
          "pose: {position: {x: 1.0, y: 2.0}}}}\" --feedback")
    print()
    print('Press Ctrl+C to stop...')

    while True:
        for p in processes:
            if p.poll() is not None:
                cleanup()
        time.sleep(1)


if __name__ == '__main__':
    main()
```

主循环检测子进程是否异常退出。如果任何进程崩溃，立即清理所有进程并退出。

### 完整文件

```python
#!/usr/bin/env python3
"""
run_navigation.py - 自主导航脚本
============================================================================

加载已有地图，启动完整 Nav2 导航栈进行自主导航。

前置条件:
  将地图文件放入固定目录:
    src/cafe_robot_nav/maps/map.yaml
    src/cafe_robot_nav/maps/map.pgm

使用:
  python3 run_navigation.py
  # 启动后在另一个终端发送导航目标:
  #   ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  #     "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 1.0, y: 2.0}}}}"
  #
  # 按 Ctrl+C 退出
============================================================================
"""

import os
import signal
import subprocess
import sys
import time

# ============================================================================
# 路径常量
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'scripts')
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'config')
NAV2_PARAMS = os.path.join(CONFIG_DIR, 'nav2_params.yaml')
MAP_FILE = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'maps', 'map.yaml')

# 需要清理的 Nav2 进程名
NAV2_PROCESS_NAMES = [
    'controller_server', 'planner_server', 'behavior_server',
    'bt_navigator', 'map_server', 'amcl', 'lifecycle_manager',
]

processes = []


def cleanup(signum=None, frame=None):
    print('\nStopping all nodes...')
    for p in reversed(processes):
        try:
            p.terminate()
        except Exception:
            pass
    for p in processes:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
    print('Done.')
    sys.exit(0)


def kill_existing_nav2():
    """杀掉所有残留的 Nav2 进程，避免重复 action server。"""
    for name in NAV2_PROCESS_NAMES:
        subprocess.run(['pkill', '-f', name],
                       capture_output=True)
    time.sleep(2)


def launch(cmd, **kwargs):
    p = subprocess.Popen(cmd, **kwargs)
    processes.append(p)
    return p


def wait_for_node(node_name, timeout=30):
    """等待节点出现在 ROS2 graph 中。"""
    for _ in range(timeout):
        r = subprocess.run(['ros2', 'node', 'list'],
                           capture_output=True, text=True)
        if node_name in r.stdout:
            return True
        time.sleep(1)
    print(f'  WARNING: node {node_name} not found after {timeout}s')
    return False


def main():
    if not os.path.exists(MAP_FILE):
        print(f'ERROR: 地图文件不存在: {MAP_FILE}')
        print(f'请先建图: python3 run_mapping.py')
        print(f'或手动复制到: {os.path.dirname(MAP_FILE)}/')
        sys.exit(1)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print('============================================')
    print('Nav2 自主导航')
    print(f'地图: {MAP_FILE}')
    print('============================================')

    # ------------------------------------------------------------------
    # Step 0: 清理残留进程
    # ------------------------------------------------------------------
    print('\n[0/4] Killing leftover Nav2 processes...')
    kill_existing_nav2()

    # ------------------------------------------------------------------
    # Step 1: topic_bridge
    # ------------------------------------------------------------------
    print('[1/4] Starting Topic Bridge...')
    launch([sys.executable, 'topic_bridge.py'], cwd=SCRIPTS_DIR)
    time.sleep(3)

    # ------------------------------------------------------------------
    # Step 2: 启动所有 Nav2 节点 (不做 lifecycle 转换)
    # ------------------------------------------------------------------
    print('[2/4] Launching all Nav2 nodes...')

    launch(['ros2', 'run', 'nav2_map_server', 'map_server',
            '--ros-args', '-p', f'yaml_filename:={MAP_FILE}'])

    launch(['ros2', 'run', 'nav2_amcl', 'amcl',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_controller', 'controller_server',
            '--ros-args', '--params-file', NAV2_PARAMS,
            '-r', 'cmd_vel:=/nav2_cmd_vel'])

    launch(['ros2', 'run', 'nav2_planner', 'planner_server',
            '--ros-args', '--params-file', NAV2_PARAMS])

    launch(['ros2', 'run', 'nav2_behaviors', 'behavior_server',
            '--ros-args', '--params-file', NAV2_PARAMS,
            '-r', 'cmd_vel:=/nav2_cmd_vel'])

    launch(['ros2', 'run', 'nav2_bt_navigator', 'bt_navigator',
            '--ros-args', '--params-file', NAV2_PARAMS])

    # ------------------------------------------------------------------
    # Step 3: 等待所有节点出现
    # ------------------------------------------------------------------
    print('[3/4] Waiting for all nodes...')
    all_nodes = [
        'map_server', 'amcl', 'controller_server',
        'planner_server', 'behavior_server', 'bt_navigator',
    ]
    for name in all_nodes:
        wait_for_node(f'/{name}')
        print(f'  /{name} ready')

    # ------------------------------------------------------------------
    # Step 4: 用 lifecycle_manager 统一激活所有节点
    # ------------------------------------------------------------------
    print('[4/4] Starting lifecycle_manager (autostart)...')
    node_names_str = str(all_nodes)
    launch(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
            '--ros-args',
            '-p', 'autostart:=true',
            '-p', f'node_names:={node_names_str}',
            '-p', 'bond_timeout:=0.0'])

    # 等待 lifecycle_manager 完成激活
    wait_for_node('/lifecycle_manager')
    time.sleep(10)

    # ------------------------------------------------------------------
    # 完成
    # ------------------------------------------------------------------
    print('\n============================================')
    print('Nav2 导航已就绪!')
    print('============================================')
    print()
    print('发送导航目标:')
    print('  ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \\')
    print("    \"{pose: {header: {frame_id: 'map'}, "
          "pose: {position: {x: 1.0, y: 2.0}}}}\" --feedback")
    print()
    print('Press Ctrl+C to stop...')

    while True:
        for p in processes:
            if p.poll() is not None:
                cleanup()
        time.sleep(1)


if __name__ == '__main__':
    main()
```

---

## 7.3 运行导航

### 前置条件

确保地图文件已就位：

```bash
ls src/cafe_robot_nav/maps/map.yaml
ls src/cafe_robot_nav/maps/map.pgm
# 如果文件不存在，先完成 Step 5 建图
```

### 启动导航

```bash
cd cafe_service_robot
python3 run_navigation.py
```

你会看到：

```
============================================
Nav2 自主导航
地图: .../maps/map.yaml
============================================

[0/4] Killing leftover Nav2 processes...
[1/4] Starting Topic Bridge...
[2/4] Launching all Nav2 nodes...
[3/4] Waiting for all nodes...
  /map_server ready
  /amcl ready
  /controller_server ready
  /planner_server ready
  /behavior_server ready
  /bt_navigator ready
[4/4] Starting lifecycle_manager (autostart)...

============================================
Nav2 导航已就绪!
============================================

发送导航目标:
  ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 1.0, y: 2.0}}}}" --feedback

Press Ctrl+C to stop...
```

### 发送导航目标（命令行方式）

打开另一个终端：

```bash
# 导航到坐标 (1.0, 2.0)
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 1.0, y: 2.0}}}}" --feedback
```

你会看到实时反馈：

```
Goal accepted with ID: xxx
Feedback:
  current_pose: ...
  distance_remaining: 2.15
Feedback:
  current_pose: ...
  distance_remaining: 1.87
...
Result:
  result: {}
Goal finished with status: SUCCEEDED
```

---

## 7.4 验证

```bash
# 检查所有节点是否运行
ros2 node list
# 应该看到:
# /topic_bridge
# /map_server
# /amcl
# /controller_server
# /planner_server
# /behavior_server
# /bt_navigator
# /lifecycle_manager

# 检查 TF 树完整性
ros2 run tf2_tools view_frames
# 应该看到: map → odom → base_link → laser_frame

# 检查 action server
ros2 action list
# 应该看到: /navigate_to_pose

# 检查地图已发布
ros2 topic echo /map --once | head -5
# 应该看到 OccupancyGrid 消息

# 检查 costmap
ros2 topic list | grep costmap
# /global_costmap/costmap
# /local_costmap/costmap
```

---

## 7.5 常见问题

| 问题 | 可能原因 | 解决方法 |
|------|----------|----------|
| "node xxx not found" 超时 | 参数文件路径错误 | 检查 NAV2_PARAMS 路径 |
| "Start occupied" 规划失败 | AMCL 初始位姿不对，机器人被定位到障碍物上 | `run_goals.py` 会自动从 odom 读取位置设置初始位姿；确认 `/odom` 话题有数据 |
| AMCL 位置跳动 0.5m+ | 激光 scan 的 frame_id 与实际安装位置不匹配 | 确认 scan frame_id 为 `laser_frame`，TF 树包含 `base_link → laser_frame` |
| 导航目标被拒绝 | costmap 认为目标点在障碍物内 | 换一个目标坐标，或减小 `inflation_radius` |
| 机器人不动 | cmd_vel 话题未连接 | 确认 topic_bridge 正在运行 |
| lifecycle_manager 超时 | 某个节点启动失败 | 检查终端错误输出 |

---

## 本步总结

| 要点 | 说明 |
|------|------|
| 启动顺序 | 清理残留 → bridge → 6 个 Nav2 节点 → lifecycle_manager |
| lifecycle_manager | autostart=true，统一管理所有节点的生命周期 |
| cmd_vel remap | controller 和 behavior 输出到 /nav2_cmd_vel |
| 信号处理 | SIGINT/SIGTERM 触发优雅清理 |

**下一步**：编写 `run_goals.py`，实现多目标自动导航。
