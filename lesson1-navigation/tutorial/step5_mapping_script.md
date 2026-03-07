# Step 5: 建图脚本 run_mapping.py

## 学习目标

完成本步骤后，你将能够：
- 用 Python 编排多个 ROS2 节点的启动顺序
- 理解 Lifecycle 节点的管理方式
- 完成一次完整的 SLAM 建图并保存地图

---

## 5.1 思路：编排多节点启动

建图需要同时运行 3 个组件：

```
topic_bridge.py          SLAM Toolbox              teleop_twist_keyboard
     │                       │                           │
     ▼                       ▼                           ▼
 桥接数据到标准话题      订阅 /scan, /odom            键盘控制机器人
                        输出 /map, TF(map→odom)        移动遍历环境
```

启动顺序很重要：
1. **先启动 topic_bridge** — 确保 `/scan`、`/odom`、`/tf` 已就绪
2. **再启动 SLAM Toolbox** — 它需要订阅这些话题
3. **最后启动键盘遥控** — 在前台运行，接收键盘输入

### Lifecycle 管理

SLAM Toolbox 是一个 **Lifecycle 节点**（ROS2 的生命周期管理机制）。它启动后处于 `unconfigured` 状态，需要手动转换：

```
unconfigured → configured → active
     │              │           │
     │    configure  │  activate │
     └──────────────┘───────────┘
```

只有在 `active` 状态下，节点才真正开始工作。

```python
def lifecycle_set(node, transition):
    """调用 ROS2 lifecycle 状态转换。"""
    subprocess.run(['ros2', 'lifecycle', 'set', node, transition],
                   capture_output=True, check=False)

# 使用:
lifecycle_set('/slam_toolbox', 'configure')
lifecycle_set('/slam_toolbox', 'activate')
```

> **为什么用 Lifecycle？** 允许在节点启动后、开始处理前做初始化检查。例如确认参数加载完毕、TF 可用等。

---

## 5.2 代码编写

创建文件 `run_mapping.py`（项目根目录）。

### 第一步：路径常量和导入

```python
#!/usr/bin/env python3
"""
run_mapping.py - SLAM 建图脚本
"""

import os
import subprocess
import sys
import time

# ============================================================================
# 路径常量
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'scripts')
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'config')
MAPS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'maps_temp')
SLAM_CONFIG = os.path.join(CONFIG_DIR, 'slam_toolbox.yaml')

# 地图保存路径 (固定)
MAP_PATH = os.path.join(MAPS_DIR, 'map')
```

> **为什么用 `maps_temp` 而不是 `maps`？** 地图先保存到临时目录，验证质量后再手动复制到 `maps/`。避免覆盖已有的好地图。

### 第二步：导入 Config

```python
# 导入 Config 获取 CMD_VEL_TOPIC (teleop 直接发给 rabo)
sys.path.insert(0, SCRIPTS_DIR)
from config import Config
```

需要 `sys.path.insert` 是因为 `config.py` 在 `scripts/` 子目录中，而 `run_mapping.py` 在项目根目录。

### 第三步：清理和保存函数

```python
# 后台子进程列表
bg_processes = []


def cleanup():
    """终止所有后台进程。"""
    for p in reversed(bg_processes):
        try:
            p.terminate()
        except Exception:
            pass
    for p in bg_processes:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()


def save_map():
    """自动保存地图到固定路径。"""
    os.makedirs(MAPS_DIR, exist_ok=True)
    print(f'\n正在保存地图: {MAP_PATH}')
    result = subprocess.run(
        ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', MAP_PATH],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print(f'地图已保存:')
        print(f'  {MAP_PATH}.yaml')
        print(f'  {MAP_PATH}.pgm')
    else:
        print(f'地图保存失败: {result.stderr}')
```

清理策略：
1. 先对所有进程发 `terminate`（SIGTERM，礼貌请求退出）
2. 等待 5 秒让进程优雅退出
3. 超时的强制 `kill`（SIGKILL）

### 第四步：Lifecycle 辅助函数

```python
def lifecycle_set(node, transition):
    """调用 ROS2 lifecycle 状态转换。"""
    subprocess.run(['ros2', 'lifecycle', 'set', node, transition],
                   capture_output=True, check=False)
```

### 第五步：主函数

```python
def main():
    if not os.path.exists(SLAM_CONFIG):
        print(f'ERROR: SLAM config not found: {SLAM_CONFIG}')
        sys.exit(1)

    print('============================================')
    print('SLAM 建图')
    print(f'地图将保存到: {MAP_PATH}.yaml')
    print('============================================')

    # ------------------------------------------------------------------
    # Step 1: 启动 topic_bridge (后台)
    # ------------------------------------------------------------------
    print('\n[1/3] Starting Topic Bridge...')
    bg_processes.append(
        subprocess.Popen([sys.executable, 'topic_bridge.py'], cwd=SCRIPTS_DIR)
    )
    time.sleep(3)

    # ------------------------------------------------------------------
    # Step 2: 启动 SLAM Toolbox (后台)
    # ------------------------------------------------------------------
    print('[2/3] Starting SLAM Toolbox...')
    bg_processes.append(
        subprocess.Popen([
            'ros2', 'run', 'slam_toolbox', 'async_slam_toolbox_node',
            '--ros-args', '--params-file', SLAM_CONFIG,
        ])
    )
    time.sleep(5)

    # SLAM Toolbox 使用 managed lifecycle，需要手动激活
    lifecycle_set('/slam_toolbox', 'configure')
    lifecycle_set('/slam_toolbox', 'activate')

    # ------------------------------------------------------------------
    # Step 3: 启动 teleop 键盘遥控 (前台，阻塞)
    # ------------------------------------------------------------------
    print('[3/3] Starting teleop...\n')
    print('使用键盘遥控机器人遍历环境，按 Ctrl+C 退出并自动保存地图\n')
    try:
        subprocess.run([
            'ros2', 'run', 'teleop_twist_keyboard', 'teleop_twist_keyboard',
            '--ros-args', '-r', f'cmd_vel:={Config.CMD_VEL_TOPIC}',
        ])
    except KeyboardInterrupt:
        pass

    # ------------------------------------------------------------------
    # 退出: 自动保存地图，然后清理
    # ------------------------------------------------------------------
    save_map()
    cleanup()
    print('Done.')


if __name__ == '__main__':
    main()
```

**关键设计细节**：

- **teleop 直接发送到 rabo**：键盘遥控通过 `-r cmd_vel:={Config.CMD_VEL_TOPIC}` 将速度命令直接 remap 到 rabo 的 `cmd_vel_diff`。建图时不经过 Nav2，所以不需要通过 topic_bridge 的反向通道。
- **time.sleep() 等待**：节点启动需要时间初始化。3 秒等 topic_bridge 就绪，5 秒等 SLAM Toolbox 加载参数。
- **Ctrl+C 退出流程**：teleop 在前台运行 → 用户按 Ctrl+C → teleop 退出 → 自动保存地图 → 清理后台进程。

### 完整文件

```python
#!/usr/bin/env python3
"""
run_mapping.py - SLAM 建图脚本
============================================================================

一键启动建图所需的全部节点，用键盘遥控机器人遍历环境。
退出时自动将地图保存到 src/cafe_robot_nav/maps_temp/map (.yaml + .pgm)。

启动的节点:
  1. topic_bridge.py           → /scan, /odom, TF(odom→base_link)
  2. async_slam_toolbox_node   → /map, TF(map→odom)
  3. teleop_twist_keyboard     → 键盘控制 (前台运行，接收键盘输入)

操作:
  python3 run_mapping.py
  # 用键盘遥控机器人遍历整个环境
  # 按 Ctrl+C 退出 → 地图自动保存
============================================================================
"""

import os
import subprocess
import sys
import time

# ============================================================================
# 路径常量
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'scripts')
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'config')
MAPS_DIR = os.path.join(SCRIPT_DIR, 'src', 'cafe_robot_nav', 'maps_temp')
SLAM_CONFIG = os.path.join(CONFIG_DIR, 'slam_toolbox.yaml')

# 地图保存路径 (固定)
MAP_PATH = os.path.join(MAPS_DIR, 'map')

# 导入 Config 获取 CMD_VEL_TOPIC (teleop 直接发给 rabo)
sys.path.insert(0, SCRIPTS_DIR)
from config import Config

# 后台子进程列表
bg_processes = []


def cleanup():
    """终止所有后台进程。"""
    for p in reversed(bg_processes):
        try:
            p.terminate()
        except Exception:
            pass
    for p in bg_processes:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()


def save_map():
    """自动保存地图到固定路径。"""
    os.makedirs(MAPS_DIR, exist_ok=True)
    print(f'\n正在保存地图: {MAP_PATH}')
    result = subprocess.run(
        ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', MAP_PATH],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print(f'地图已保存:')
        print(f'  {MAP_PATH}.yaml')
        print(f'  {MAP_PATH}.pgm')
    else:
        print(f'地图保存失败: {result.stderr}')


def lifecycle_set(node, transition):
    """调用 ROS2 lifecycle 状态转换。"""
    subprocess.run(['ros2', 'lifecycle', 'set', node, transition],
                   capture_output=True, check=False)


def main():
    if not os.path.exists(SLAM_CONFIG):
        print(f'ERROR: SLAM config not found: {SLAM_CONFIG}')
        sys.exit(1)

    print('============================================')
    print('SLAM 建图')
    print(f'地图将保存到: {MAP_PATH}.yaml')
    print('============================================')

    # ------------------------------------------------------------------
    # Step 1: 启动 topic_bridge (后台)
    # 桥接 rabo 话题到 Nav2 标准话题，时间戳改写为系统时钟
    # ------------------------------------------------------------------
    print('\n[1/3] Starting Topic Bridge...')
    bg_processes.append(
        subprocess.Popen([sys.executable, 'topic_bridge.py'], cwd=SCRIPTS_DIR)
    )
    time.sleep(3)

    # ------------------------------------------------------------------
    # Step 2: 启动 SLAM Toolbox (后台)
    # 订阅 /scan + /odom，输出 /map 和 TF(map→odom)
    # ------------------------------------------------------------------
    print('[2/3] Starting SLAM Toolbox...')
    bg_processes.append(
        subprocess.Popen([
            'ros2', 'run', 'slam_toolbox', 'async_slam_toolbox_node',
            '--ros-args', '--params-file', SLAM_CONFIG,
        ])
    )
    time.sleep(5)

    # SLAM Toolbox 使用 managed lifecycle，需要手动激活
    lifecycle_set('/slam_toolbox', 'configure')
    lifecycle_set('/slam_toolbox', 'activate')

    # ------------------------------------------------------------------
    # Step 3: 启动 teleop 键盘遥控 (前台，阻塞)
    # 速度命令直接发到 rabo cmd_vel_diff 话题
    # ------------------------------------------------------------------
    print('[3/3] Starting teleop...\n')
    print('使用键盘遥控机器人遍历环境，按 Ctrl+C 退出并自动保存地图\n')
    try:
        subprocess.run([
            'ros2', 'run', 'teleop_twist_keyboard', 'teleop_twist_keyboard',
            '--ros-args', '-r', f'cmd_vel:={Config.CMD_VEL_TOPIC}',
        ])
    except KeyboardInterrupt:
        pass

    # ------------------------------------------------------------------
    # 退出: 自动保存地图，然后清理
    # ------------------------------------------------------------------
    save_map()
    cleanup()
    print('Done.')


if __name__ == '__main__':
    main()
```

---

## 5.3 实操：建图流程

### 运行建图

```bash
cd cafe_service_robot
python3 run_mapping.py
```

你会看到：

```
============================================
SLAM 建图
地图将保存到: .../maps_temp/map.yaml
============================================

[1/3] Starting Topic Bridge...
[2/3] Starting SLAM Toolbox...
[3/3] Starting teleop...

使用键盘遥控机器人遍历环境，按 Ctrl+C 退出并自动保存地图
```

### 键盘操作

teleop_twist_keyboard 的按键：

```
   u    i    o
   j    k    l
   m    ,    .

i : 前进        , : 后退
j : 左转        l : 右转
u : 左前        o : 右前
m : 左后        . : 右后
k : 停止

q/z : 增加/减少 最大速度 10%
w/x : 增加/减少 线速度 10%
e/c : 增加/减少 角速度 10%
```

### 建图技巧

1. **慢速移动**：速度不要太快，给 SLAM 足够时间匹配
2. **多次经过**：重要区域（走廊、门口）多走几次
3. **闭合回路**：走一圈回到起点，触发回环检测修正地图
4. **避免急转弯**：缓慢转弯，减少里程计漂移

### 实时监控（可选）

在另一个终端：

```bash
# 查看地图话题是否在更新
ros2 topic hz /map
# 应该每 2 秒更新一次 (map_update_interval: 2.0)

# 查看 TF 树 (确认 map→odom→base_link 完整)
ros2 run tf2_tools view_frames
# 生成 frames.pdf，打开查看
```

### 保存地图

按 `Ctrl+C` 退出，地图自动保存：

```
正在保存地图: .../maps_temp/map
地图已保存:
  .../maps_temp/map.yaml
  .../maps_temp/map.pgm
Done.
```

### 复制地图到正式目录

确认地图质量后：

```bash
cp src/cafe_robot_nav/maps_temp/map.yaml src/cafe_robot_nav/maps/map.yaml
cp src/cafe_robot_nav/maps_temp/map.pgm src/cafe_robot_nav/maps/map.pgm
```

> **如何判断地图质量？** 用图片查看器打开 `map.pgm`，检查墙壁是否笔直、空间比例是否正确、没有大片灰色（未探索）区域。

---

## 5.4 验证

```bash
# 确认地图文件存在
ls -la src/cafe_robot_nav/maps_temp/map.*
# 应该看到 map.yaml 和 map.pgm

# 查看地图元数据
cat src/cafe_robot_nav/maps_temp/map.yaml
# 包含 resolution, origin, image 等信息

# 查看地图图片 (Linux)
eog src/cafe_robot_nav/maps_temp/map.pgm
# 或者用任何图片查看器打开
```

---

## 5.5 常见问题

| 问题 | 可能原因 | 解决方法 |
|------|----------|----------|
| 地图全灰，没有建图 | SLAM 没有收到 /scan 数据 | 检查 topic_bridge 是否正常运行，`ros2 topic hz /scan` |
| 地图歪斜或不准确 | 里程计漂移严重 | 速度放慢，多做回环 |
| 保存地图失败 | SLAM 节点已退出 | 确保按 Ctrl+C 后快速保存 |
| teleop 无法控制机器人 | CMD_VEL_TOPIC 不匹配 | 检查 config.py 中的话题名是否正确 |

---

## 本步总结

| 要点 | 说明 |
|------|------|
| 启动顺序 | topic_bridge → SLAM Toolbox → teleop |
| Lifecycle | configure → activate 才开始建图 |
| 地图保存 | 退出时自动调用 map_saver_cli |
| 输出文件 | map.yaml (元数据) + map.pgm (占据栅格图) |

**下一步**：配置 Nav2 导航参数，为自主导航做准备。
