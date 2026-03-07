# Step 3: 话题桥接 topic_bridge.py

## 学习目标

完成本步骤后，你将理解：
- 为什么需要话题桥接
- 时间戳改写策略及其原因
- Frame ID 重映射的机制
- TF 过滤的必要性
- 激光雷达 frame 与静态 TF 的关系
- 如何编写一个完整的 ROS2 节点

---

## 3.1 思路：为什么需要桥接

Nav2 导航栈对输入数据有严格要求：

| 要求 | rabo 实际情况 | 问题 |
|------|--------------|------|
| 话题名 `/scan` | `/{ns}/tp_lid_xxx` | 名称不匹配 |
| 话题名 `/odom` | `/{ns}/tp_odom_xxx` | 名称不匹配 |
| TF 发布到 `/tf` | 发布到 `/{ns}/tp_tf` | 名称不匹配 |
| 标准 frame_id | 可能使用内部名称 | frame 不识别 |
| 时间戳与系统时钟一致 | 可能使用仿真时间 | TF 超时报错 |

如果直接让 Nav2 订阅 rabo 话题，会导致：
- Nav2 找不到 `/scan`、`/odom` 数据
- TF 树断裂，无法定位
- 时间戳不同步，消息被丢弃

**解决方案**：写一个桥接节点，完成三件事：
1. **话题转发**：从 rabo 话题订阅，重新发布到标准话题
2. **时间戳改写**：统一为系统时钟
3. **Frame ID 映射**：转为 Nav2 标准名称

---

## 3.2 时间戳策略

这是整个桥接中最关键的设计决策。

### 问题

rabo 仿真内部可能使用自己的时间基准。Nav2 节点使用系统时钟。如果两边时间不一致：
- TF 查找会报 "Could not find transform" 错误（因为变换已经 "过期"）
- 消息会被认为是 "过时" 数据而被丢弃

### 方案

**所有转发消息的时间戳统一改写为当前系统时钟**：

```python
def now(self):
    """当前系统时钟时间戳。"""
    return self.get_clock().now().to_msg()
```

这个方案的优点：
- 不需要 `/clock` 话题（不依赖 `use_sim_time`）
- 不需要计算仿真时间与系统时间的偏移
- 对仿真和真机都适用

---

## 3.3 Frame ID 重映射

rabo 内部可能使用与 Nav2 标准不同的 frame 名称。我们需要一个映射函数：

```python
def map_frame_name(self, frame_id: str) -> str:
    """将 rabo 内部 frame 名称映射为 Nav2 标准名称。"""
    if frame_id == 'odom' or 'odom' in frame_id.lower():
        return 'odom'
    if frame_id == Config.rabo_BASE_LINK:
        return 'base_link'
    if frame_id.startswith('link_') or 'link_' in frame_id:
        return 'base_link'
    return frame_id
```

映射规则：
- 包含 "odom" 的 → `odom`
- `base_link` 或包含 `link_` 的 → `base_link`
- 其他保持不变

---

## 3.4 TF 过滤

### 为什么只转发 odom → base_link

rabo 内部的 TF 树可能包含很多变换（关节、传感器等），但 Nav2 只需要：

```
odom → base_link
```

如果不过滤，多余的 TF 变换可能与 Nav2 自己发布的变换冲突，导致 TF 树异常。

```python
def tf_callback(self, msg: TFMessage):
    """只保留 odom → base_link，重写时间戳和 frame_id。"""
    for transform in msg.transforms:
        parent = self.map_frame_name(transform.header.frame_id)
        child = self.map_frame_name(transform.child_frame_id)

        if parent == 'odom' and child == 'base_link':
            transform.header.stamp = self.now()
            transform.header.frame_id = parent
            transform.child_frame_id = child
            self.tf_broadcaster.sendTransform(transform)
```

---

## 3.5 激光雷达 frame 与静态 TF

### 为什么激光数据不能用 `base_link` frame？

激光雷达安装在机器人前方 30cm 处（`Config.LASER_X = 0.3`），而 `base_link` 是机器人中心。如果把激光数据的 `frame_id` 设为 `base_link`，AMCL 会认为所有激光束都从机器人中心发出，产生 **~30cm 的系统性定位偏差**，导致：

- AMCL 位置在每次更新时跳动 0.5-1.0m
- 机器人围绕目标点振荡，无法到达
- 地图匹配质量差，粒子滤波不收敛

### 解决方案：独立 laser_frame + 静态 TF

1. 激光数据的 `frame_id` 设为 `laser_frame`（独立的传感器坐标系）
2. 发布一个静态 TF：`base_link → laser_frame`，偏移量 (0.3, 0.0, 0.3)
3. AMCL 自动查找 TF 链 `base_link → laser_frame`，正确补偿传感器安装偏移

```
TF 树:
  map → odom → base_link → laser_frame
                              ↑
                    静态 TF (0.3, 0.0, 0.3)
```

---

## 3.6 代码编写

创建文件 `src/cafe_robot_nav/scripts/topic_bridge.py`。

### 第一步：导入依赖

```python
#!/usr/bin/env python3
"""
topic_bridge.py - rabo 话题桥接节点
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import Twist
import tf2_ros
from geometry_msgs.msg import TransformStamped
from config import Config
```

各依赖说明：
- `rclpy` / `Node`：ROS2 Python 客户端库的核心
- `LaserScan`：激光雷达数据消息
- `Odometry`：里程计消息
- `TFMessage`：坐标变换消息
- `Twist`：速度命令消息
- `tf2_ros`：TF2 广播器，用于发布坐标变换
- `TransformStamped`：静态 TF 变换消息
- `Config`：我们上一步写的配置文件

### 第二步：定义节点类

```python
class TopicBridge(Node):
    """桥接 rabo 自定义话题到 Nav2 标准话题。"""

    def __init__(self):
        super().__init__('topic_bridge')

        # Nav2 标准 frame 名称
        self.base_frame = 'base_link'
        self.odom_frame = 'odom'
        self.laser_frame = 'laser_frame'

        # === base_link → laser_frame 静态 TF ===
        self.static_tf_broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        self._publish_laser_static_tf()
```

`StaticTransformBroadcaster` 只需发布一次，TF 系统会自动保持（latched）。

### 第三步：创建订阅者和发布者

```python
        # === 激光雷达桥接 ===
        self.scan_sub = self.create_subscription(
            LaserScan, Config.LASER_SCAN_TOPIC, self.scan_callback, 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)

        # === 里程计桥接 ===
        self.odom_sub = self.create_subscription(
            Odometry, Config.ODOM_TOPIC, self.odom_callback, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        # === TF 桥接 ===
        self.tf_sub = self.create_subscription(
            TFMessage, Config.TF_TOPIC, self.tf_callback, 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # === 速度命令桥接 (Nav2 → rabo) ===
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/nav2_cmd_vel', self.cmd_vel_callback, 10)
        self.cmd_vel_pub = self.create_publisher(Twist, Config.CMD_VEL_TOPIC, 10)
```

注意数据流方向：
- 激光、里程计、TF：**rabo → Nav2**（从自定义话题订阅，发布到标准话题）
- 速度命令：**Nav2 → rabo**（从 `/nav2_cmd_vel` 订阅，转发到 rabo 的 `cmd_vel_diff`）

> **为什么速度命令用 `/nav2_cmd_vel` 而不是 `/cmd_vel`？** 因为 Nav2 的 controller_server 默认输出到 `/cmd_vel`，我们在启动时通过 remap 将其重定向到 `/nav2_cmd_vel`，topic_bridge 再转发到 rabo。这样可以避免话题名冲突。

### 第四步：编写回调函数

**静态 TF 发布**：

```python
    def _publish_laser_static_tf(self):
        """发布 base_link → laser_frame 静态变换。"""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.base_frame
        t.child_frame_id = self.laser_frame
        t.transform.translation.x = Config.LASER_X
        t.transform.translation.y = Config.LASER_Y
        t.transform.translation.z = Config.LASER_Z
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)
```

使用 `Config.LASER_X/Y/Z` 保持与 `config.py` 中的物理参数一致。

**激光雷达回调**：

```python
    def scan_callback(self, msg: LaserScan):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.laser_frame
        self.scan_pub.publish(msg)
```

注意 `frame_id` 设为 `self.laser_frame`（即 `laser_frame`），而不是 `base_link`。AMCL 会通过 TF 查找 `laser_frame` 相对于 `base_link` 的位置偏移，正确处理传感器安装位置。

**里程计回调**：

```python
    def odom_callback(self, msg: Odometry):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        self.odom_pub.publish(msg)
```

Odometry 消息有两个 frame：`header.frame_id`（参考坐标系）和 `child_frame_id`（机器人坐标系）。

**TF 回调**（已在 3.4 节讲解）：

```python
    def tf_callback(self, msg: TFMessage):
        """只保留 odom → base_link，重写时间戳和 frame_id。"""
        for transform in msg.transforms:
            parent = self.map_frame_name(transform.header.frame_id)
            child = self.map_frame_name(transform.child_frame_id)

            if parent == 'odom' and child == 'base_link':
                transform.header.stamp = self.now()
                transform.header.frame_id = parent
                transform.child_frame_id = child
                self.tf_broadcaster.sendTransform(transform)
```

**速度命令回调**：

```python
    def cmd_vel_callback(self, msg: Twist):
        self.cmd_vel_pub.publish(msg)
```

最简单的一个——直接转发，不需要改写任何内容。

### 第五步：辅助方法和主函数

```python
    def now(self):
        """当前系统时钟时间戳。"""
        return self.get_clock().now().to_msg()

    def map_frame_name(self, frame_id: str) -> str:
        """将 rabo 内部 frame 名称映射为 Nav2 标准名称。"""
        if frame_id == 'odom' or 'odom' in frame_id.lower():
            return 'odom'
        if frame_id == Config.rabo_BASE_LINK:
            return 'base_link'
        if frame_id.startswith('link_') or 'link_' in frame_id:
            return 'base_link'
        return frame_id


def main(args=None):
    rclpy.init(args=args)
    node = TopicBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
```

### 完整文件

```python
#!/usr/bin/env python3
"""
topic_bridge.py - rabo 话题桥接节点
============================================================================

将 rabo 自定义命名空间下的话题桥接到 Nav2 标准话题。
纯话题转发，不依赖任何 SDK。

四条数据流：

  1. 激光雷达:  /{ns}/tp_lid_xxx  → [重写时间戳 + frame_id] → /scan
  2. 里程计:    /{ns}/tp_odom_xxx → [重写时间戳 + frame_id] → /odom
  3. TF:        /{ns}/tp_tf       → [过滤 odom→base_link, 重写时间戳 + frame_id] → /tf
  4. 速度命令:  /nav2_cmd_vel     → /{ns}/cmd_vel_diff

时间戳策略：
  所有转发的消息时间戳统一改写为当前系统时钟 (wall clock)。
  这样无论 rabo 内部使用什么时间基准 (仿真时间/系统时间)，
  Nav2 侧都能正常工作，也不需要 /clock 话题。
  适用于仿真和真机。
============================================================================
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import Twist
import tf2_ros
from geometry_msgs.msg import TransformStamped
from config import Config


class TopicBridge(Node):
    """桥接 rabo 自定义话题到 Nav2 标准话题。

    所有转发消息的时间戳统一改写为系统时钟，不依赖 use_sim_time。
    """

    def __init__(self):
        super().__init__('topic_bridge')

        # Nav2 标准 frame 名称
        self.base_frame = 'base_link'
        self.odom_frame = 'odom'
        self.laser_frame = 'laser_frame'

        # === base_link → laser_frame 静态 TF ===
        self.static_tf_broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        self._publish_laser_static_tf()

        # === 激光雷达桥接 ===
        self.scan_sub = self.create_subscription(
            LaserScan, Config.LASER_SCAN_TOPIC, self.scan_callback, 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)

        # === 里程计桥接 ===
        self.odom_sub = self.create_subscription(
            Odometry, Config.ODOM_TOPIC, self.odom_callback, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        # === TF 桥接 ===
        self.tf_sub = self.create_subscription(
            TFMessage, Config.TF_TOPIC, self.tf_callback, 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # === 速度命令桥接 (Nav2 → rabo) ===
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/nav2_cmd_vel', self.cmd_vel_callback, 10)
        self.cmd_vel_pub = self.create_publisher(Twist, Config.CMD_VEL_TOPIC, 10)

        self.get_logger().info('TopicBridge initialized')
        self.get_logger().info(f'  Scan: {Config.LASER_SCAN_TOPIC} -> /scan (frame: {self.laser_frame})')
        self.get_logger().info(f'  Odom: {Config.ODOM_TOPIC} -> /odom')
        self.get_logger().info(f'  TF:   {Config.TF_TOPIC} -> /tf')
        self.get_logger().info(f'  Cmd:  /nav2_cmd_vel -> {Config.CMD_VEL_TOPIC}')

    def _publish_laser_static_tf(self):
        """发布 base_link → laser_frame 静态变换。"""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.base_frame
        t.child_frame_id = self.laser_frame
        t.transform.translation.x = Config.LASER_X
        t.transform.translation.y = Config.LASER_Y
        t.transform.translation.z = Config.LASER_Z
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)
        self.get_logger().info(
            f'  Static TF: {self.base_frame} -> {self.laser_frame} '
            f'({Config.LASER_X}, {Config.LASER_Y}, {Config.LASER_Z})')

    def now(self):
        """当前系统时钟时间戳。"""
        return self.get_clock().now().to_msg()

    def scan_callback(self, msg: LaserScan):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.laser_frame
        self.scan_pub.publish(msg)

    def odom_callback(self, msg: Odometry):
        msg.header.stamp = self.now()
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        self.odom_pub.publish(msg)

    def tf_callback(self, msg: TFMessage):
        """只保留 odom → base_link，重写时间戳和 frame_id。"""
        for transform in msg.transforms:
            parent = self.map_frame_name(transform.header.frame_id)
            child = self.map_frame_name(transform.child_frame_id)

            if parent == 'odom' and child == 'base_link':
                transform.header.stamp = self.now()
                transform.header.frame_id = parent
                transform.child_frame_id = child
                self.tf_broadcaster.sendTransform(transform)

    def cmd_vel_callback(self, msg: Twist):
        self.cmd_vel_pub.publish(msg)

    def map_frame_name(self, frame_id: str) -> str:
        """将 rabo 内部 frame 名称映射为 Nav2 标准名称。"""
        if frame_id == 'odom' or 'odom' in frame_id.lower():
            return 'odom'
        if frame_id == Config.rabo_BASE_LINK:
            return 'base_link'
        if frame_id.startswith('link_') or 'link_' in frame_id:
            return 'base_link'
        return frame_id


def main(args=None):
    rclpy.init(args=args)
    node = TopicBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
```

---

## 3.6 验证

### 启动桥接节点

```bash
cd src/cafe_robot_nav/scripts
python3 topic_bridge.py
```

你应该看到：

```
[INFO] [topic_bridge]: TopicBridge initialized
[INFO] [topic_bridge]:   Static TF: base_link -> laser_frame (0.3, 0.0, 0.3)
[INFO] [topic_bridge]:   Scan: /gs_xxx/tp_lid_xxx -> /scan (frame: laser_frame)
[INFO] [topic_bridge]:   Odom: /gs_xxx/tp_odom_xxx -> /odom
[INFO] [topic_bridge]:   TF:   /gs_xxx/tp_tf -> /tf
[INFO] [topic_bridge]:   Cmd:  /nav2_cmd_vel -> /gs_xxx/cmd_vel_diff
```

### 验证话题转发

在另一个终端：

```bash
# 检查标准话题是否出现
ros2 topic list | grep -E "^/(scan|odom|tf)$"
# 应该看到:
# /scan
# /odom
# /tf

# 检查激光数据频率
ros2 topic hz /scan
# 应该看到约 5-10 Hz

# 查看一条里程计消息
ros2 topic echo /odom --once
# 确认 header.frame_id = "odom", child_frame_id = "base_link"

# 检查激光数据 frame_id
ros2 topic echo /scan --once | grep frame_id
# 应该看到: frame_id: laser_frame

# 检查 TF 树
ros2 run tf2_tools view_frames
# 应能看到 odom → base_link → laser_frame 的变换
```

### 验证速度命令

```bash
# 向 /nav2_cmd_vel 发送一条速度命令
ros2 topic pub /nav2_cmd_vel geometry_msgs/Twist \
  "{linear: {x: 0.1}, angular: {z: 0.0}}" --once

# 机器人应该向前移动一小段距离
```

---

## 本步总结

| 要点 | 说明 |
|------|------|
| 4 条数据流 | scan、odom、TF (rabo→Nav2)，cmd_vel (Nav2→rabo) |
| 时间戳改写 | 统一使用系统时钟，不依赖 use_sim_time |
| Frame ID 映射 | rabo 内部名称 → Nav2 标准名称 |
| TF 过滤 | 只转发 odom → base_link |
| 激光 frame | 使用独立 `laser_frame`，通过静态 TF 连接到 `base_link` |
| 静态 TF | `base_link → laser_frame` 偏移 (0.3, 0.0, 0.3)，补偿传感器安装位置 |

**下一步**：配置 SLAM Toolbox 参数，为建图做准备。
