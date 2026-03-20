# R1 移动底盘设计文档

## 1. 概述

R1 底盘是 Galaxea R1 系列人形机器人的移动平台。三轮舵轮结构，每个轮组包含一个转向关节（JointPositionController，位置控制）和一个驱动轮关节（JointController，速度控制）。通过 Float64 topic 直接控制 6 个关节。

### 1.1 定位

**直接关节控制层**：通过 Float64 publisher 控制转向位置和轮子速度，内置梯形加减速，提供简洁的 `drive()` / `spin()` API。

### 1.2 双模式架构

通过 `mode` 参数切换仿真/真实硬件。两种模式都返回 `SteeringChassisClient`，用户拿到的永远是客户端：

- **`mode='sim'`**（默认）：自动启动 SteeringChassisBase 服务端节点 + 返回 SteeringChassisClient
- **`mode='real'`**：仅返回 SteeringChassisClient，连接已有的远程节点

### 1.3 设计原则

- 只提供两个运动方法：`drive()`（直行）和 `spin()`（原地旋转）
- 内置梯形加减速控制（线加速度 0.3 m/s²，角加速度 0.2 rad/s²）
- 自动从 API 获取关节 topic 和 odom/tf topic

## 2. 能力边界

### 2.1 提供的能力

| 能力 | Python API | 通信方式 |
|------|------------|----------|
| 直行 | `drive()` | Service |
| 原地旋转 | `spin()` | Service |
| 停止 | `stop()` | Service |
| 里程计数据 | `get_odom_data()` | Topic 订阅 |
| TF 数据 | `get_tf_data()` | Topic 订阅 |
| Topic 名称 | `odom_topic` / `tf_topic` 属性 | - |

### 2.2 不提供的能力

| 能力 | 原因 | 替代方案 |
|------|------|----------|
| 路径规划 | 超出范围 | 使用 Nav2 |
| 避障 | 需要传感器 | 使用 Nav2 |
| SLAM | 需要传感器 | 使用 slam_toolbox |
| 弧线运动 | 当前只支持直行和原地旋转 | - |

## 3. 类设计

### 3.1 类继承结构

```
Node (rclpy)
    └── SteeringChassisBase
            └── GalaxeaR1LiteChassis (服务端，sim 模式内部启动)

SteeringChassisClient (客户端，两种模式都返回这个)
```

`GalaxeaR1LiteChassis.__new__` 始终返回 `SteeringChassisClient`：
- `mode='sim'` → 先启动 SteeringChassisBase 服务端节点，再返回 `SteeringChassisClient`
- `mode='real'` → 直接返回 `SteeringChassisClient`（服务端已在远程运行）

### 3.2 固定参数（类属性）

| 参数 | 值 | 说明 |
|------|-----|------|
| `ROBOT_TYPE` | `'r1_base'` | API 调用标识 |
| `NUM_WHEELS` | `3` | 轮组数量 |
| `WHEEL_RADIUS` | `0.07` m | 车轮半径 |
| `TURNING_RADIUS` | `0.2926` m | 原地旋转半径 |
| `SPIN_STEERING_ANGLES` | `[1.57, 0.61, -0.61]` rad | 旋转时各轮转向角 |
| `SPIN_WHEEL_DIRECTIONS` | `[1, -1, 1]` | 旋转时各轮方向（2 号轮反向） |
| `LINEAR_ACCEL` | `0.3` m/s² | 直行加减速 |
| `ANGULAR_ACCEL` | `0.2` rad/s² | 旋转加减速 |

### 3.3 关节结构

6 个关节交替排列：

| 索引 | 类型 | 控制器 | 控制量 |
|------|------|--------|--------|
| 0 | 转向关节 1 | JointPositionController | 位置 (rad) |
| 1 | 驱动轮 1 | JointController | 速度 (rad/s) |
| 2 | 转向关节 2 | JointPositionController | 位置 (rad) |
| 3 | 驱动轮 2 | JointController | 速度 (rad/s) |
| 4 | 转向关节 3 | JointPositionController | 位置 (rad) |
| 5 | 驱动轮 3 | JointController | 速度 (rad/s) |

### 3.4 GalaxeaR1LiteChassis 类定义

```python
from rabo_robocap.base import SteeringChassisBase
from rabo_robocap.utils.config import fetch_robot_config

class GalaxeaR1LiteChassis(SteeringChassisBase):

    ROBOT_TYPE = 'r1_base'
    NUM_WHEELS = 3
    WHEEL_RADIUS = 0.07
    TURNING_RADIUS = 0.2926
    SPIN_STEERING_ANGLES = [1.57, 0.61, -0.61]
    SPIN_WHEEL_DIRECTIONS = [1, -1, 1]

    def __new__(cls,
                robot_id: str,
                mode: str = 'sim',
                scene_id: Optional[str] = None,
                joints: Optional[List[Dict]] = None):
        from ..clients.steering_chassis_client import SteeringChassisClient

        name = "r_" + robot_id

        if mode == 'real':
            client = SteeringChassisClient(name=name, mode='real')
            client._server = None
            return client

        odom_topic = None
        tf_topic = None
        if joints is None:
            config = fetch_robot_config(cls.ROBOT_TYPE, robot_id, mode, scene_id)
            joints = config['joints']
            odom_config = config.get('odom', {})
            odom_topic = odom_config.get('odom_topic')
            tf_topic = odom_config.get('tf_topic')

        server = SteeringChassisBase.__new__(cls)
        SteeringChassisBase.__init__(server, name, joints)

        client = SteeringChassisClient(
            name=name, mode='sim',
            odom_topic=odom_topic, tf_topic=tf_topic,
        )
        client._server = server
        return client

    def __init__(self, robot_id, mode='sim', scene_id=None, joints=None):
        pass
```

## 4. 实例化参数

| 参数 | 类型 | sim 模式 | real 模式 | 说明 |
|------|------|----------|-----------|------|
| robot_id | str | 必填 | 必填 | 机器人 ID |
| mode | str | 默认 `'sim'` | `'real'` | 运行模式 |
| scene_id | str | 可选 | 不需要 | 场景 ID |
| joints | List[Dict] | 可选 | 不需要 | 关节配置（默认从 API 获取） |

### 4.1 环境变量

| 环境变量 | 说明 |
|----------|------|
| `RABO_API_HOST` | API 服务地址（必须设置） |
| `RDTP_USER_SCENE` | 场景 ID（如未通过参数传入则必须设置） |

## 5. 公开接口

### 5.1 drive()

```python
def drive(self, velocity: float):
    """
    直行（平滑加减速）

    Args:
        velocity: 线速度 (m/s)，正值前进，负值后退
    """
```

内部逻辑：
1. 转向关节全部设为 0.0（直行）
2. 轮子角速度 = velocity / WHEEL_RADIUS

### 5.2 spin()

```python
def spin(self, angular_velocity: float):
    """
    原地旋转（平滑加减速）

    Args:
        angular_velocity: 角速度 (rad/s)，正值顺时针
    """
```

内部逻辑：
1. 转向关节设为 `SPIN_STEERING_ANGLES`
2. 轮子线速度 = angular_velocity × TURNING_RADIUS
3. 轮子角速度 = 轮子线速度 / WHEEL_RADIUS
4. 各轮方向按 `SPIN_WHEEL_DIRECTIONS` 取正/反

### 5.3 stop()

```python
def stop(self):
    """停止运动（平滑减速到零）"""
```

### 5.4 get_odom_data()

```python
def get_odom_data(self) -> dict:
    """
    获取最新里程计数据

    Returns:
        dict: {
            'position': {'x': float, 'y': float, 'z': float},
            'orientation': {'x': float, 'y': float, 'z': float, 'w': float},
            'linear_velocity': {'x': float, 'y': float, 'z': float},
            'angular_velocity': {'x': float, 'y': float, 'z': float},
        }
        未收到数据时返回 None
    """
```

### 5.5 get_tf_data()

```python
def get_tf_data(self) -> dict:
    """
    获取最新 TF 数据

    Returns:
        dict: {
            'translation': {'x': float, 'y': float, 'z': float},
            'rotation': {'x': float, 'y': float, 'z': float, 'w': float},
            'frame_id': str,
            'child_frame_id': str,
        }
        未收到数据时返回 None
    """
```

### 5.6 odom_topic / tf_topic 属性

```python
base.odom_topic  # str, 里程计 topic 名称（用户可直接订阅）
base.tf_topic    # str, TF topic 名称（用户可直接订阅）
```

### 5.7 shutdown()

```python
def shutdown(self):
    """关闭客户端（sim 模式下同时关闭服务端）"""
```

## 6. Topic 通信

| Topic | 类型 | 方向 | 说明 |
|-------|------|------|------|
| joints[0].cmd | std_msgs/Float64 | Publish | 转向关节 1 位置 |
| joints[1].cmd | std_msgs/Float64 | Publish | 驱动轮 1 速度 |
| joints[2].cmd | std_msgs/Float64 | Publish | 转向关节 2 位置 |
| joints[3].cmd | std_msgs/Float64 | Publish | 驱动轮 2 速度 |
| joints[4].cmd | std_msgs/Float64 | Publish | 转向关节 3 位置 |
| joints[5].cmd | std_msgs/Float64 | Publish | 驱动轮 3 速度 |
| odom_topic | nav_msgs/Odometry | Subscribe | 里程计（客户端订阅） |
| tf_topic | tf2_msgs/TFMessage | Subscribe | TF 变换（客户端订阅） |

## 7. ROS2 Service 接口

| 接口 | 类型 | 说明 |
|------|------|------|
| `{name}/set_velocity` | SetVelocity | angular_z != 0 → spin，linear_x != 0 → drive，否则 stop |
| `{name}/stop` | Stop | 停止运动 |

## 8. 加减速控制

50Hz 后台线程执行梯形速度斜坡：

- `drive()` / `spin()` 设置目标速度，立即返回
- 每 20ms 按加速度限制递增/递减当前速度，直到达到目标值
- `stop()` 将目标设为 0，平滑减速
- drive ↔ spin 模式切换时，当前速度先归零再开始加速

| 模式 | 加速度 | 0 → 0.5 耗时 |
|------|--------|--------------|
| drive | 0.3 m/s² | ~1.67s |
| spin | 0.2 rad/s² | ~2.5s |

## 9. 使用示例

### 9.1 Gazebo 仿真（sim 模式）

```python
from rabo_robocap import GalaxeaR1LiteChassis

def main():
    base = GalaxeaR1LiteChassis(robot_id='r1_base', mode='sim')

    # 直行
    base.drive(0.5)       # 前进 0.5 m/s
    base.drive(-0.3)      # 后退 0.3 m/s

    # 原地旋转
    base.spin(0.3)        # 顺时针 0.3 rad/s

    # 获取里程计
    odom = base.get_odom_data()
    if odom:
        pos = odom['position']
        print(f"位置: x={pos['x']:.2f}, y={pos['y']:.2f}")

    # 获取 TF
    tf = base.get_tf_data()

    # 获取 topic 名称（供用户自行订阅）
    print(f"odom topic: {base.odom_topic}")
    print(f"tf topic: {base.tf_topic}")

    base.stop()
    base.shutdown()
```

### 9.2 真实硬件（real 模式）

```python
from rabo_robocap import GalaxeaR1LiteChassis

def main():
    base = GalaxeaR1LiteChassis(robot_id='r1_base', mode='real')

    base.drive(0.3)
    base.stop()
    base.shutdown()
```

## 10. 注意事项

1. **环境变量**：使用前需设置 `RABO_API_HOST` 和 `RDTP_USER_SCENE`（或通过参数传入 scene_id）
2. **节点自管理**：不要添加到外部 executor
3. **返回类型**：两种模式都返回 `SteeringChassisClient` 实例，不是 `GalaxeaR1LiteChassis`/`SteeringChassisBase`
4. **服务端生命周期**：sim 模式下服务端引用保存在 `client._server` 属性中，`shutdown()` 时自动清理
5. **odom/tf**：客户端直接订阅 topic，不经过 Service，数据延迟等于 topic 发布周期（默认 50Hz = 20ms）
6. **模式切换**：drive ↔ spin 切换时速度会先归零再加速到新目标，避免突变
