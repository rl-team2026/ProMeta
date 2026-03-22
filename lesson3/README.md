# Lesson 3：机械臂抓取与放置

## 一、课程目标

在 Lesson 2 中，我们让机器人学会了"看"——通过双目视觉识别杯子并计算出三维坐标。但光知道杯子在哪还不够，机器人还需要能"动手"把杯子抓起来、放到指定位置。

本课程的目标是让机器人具备**操作能力**：根据视觉检测到的杯子位置，自动选择左/右机械臂，完成抓取和放置动作。

**完成本课程后，你将获得：**

- 理解机械臂、夹爪、躯干的控制 API
- 掌握底盘坐标系到机械臂坐标系的变换方法
- 一个封装好的 `Serve` 类，提供 `take_cup()` 和 `place_cup()` 接口
- 能够实现视觉引导的自动抓取与放置

---

## 二、核心问题拆解

"抓取杯子"可以拆解为以下子问题：

| 子问题 | 输入 | 输出 | 解决方案 |
|--------|------|------|----------|
| **定位**：杯子在哪里？ | 双目图像 | 底盘坐标 (x, y, z) | Lesson 2 的 CupDetector |
| **选臂**：用哪只手？ | 杯子 y 坐标 | 左臂/右臂 | y > 0 用左臂，y ≤ 0 用右臂 |
| **坐标变换**：臂坐标是多少？ | 底盘坐标 | 臂坐标 | 减去机械臂安装偏移量 |
| **抓取**：怎么拿起来？ | 臂坐标 | 抓取动作序列 | 移动→张开→下降→夹紧→抬起 |
| **放置**：怎么放下去？ | 预设关节角 | 放置动作序列 | 移到放置位→下降→松开→抬起 |

---

## 三、硬件控制 API

### 3.1 机械臂（GalaxeaA1X）

Galaxea R1-Lite 配备左右两条 6 自由度机械臂。

```python
from rabo_robocap import GalaxeaA1X

arm = GalaxeaA1X(robot_id=Config.LEFT_ARM_ID, mode='sim')
```

| 方法 | 参数 | 说明 |
|------|------|------|
| `move_to(x, y, z, ROLL, PITCH, YAW)` | 笛卡尔坐标 + 姿态角 | 末端移动到指定位置 |
| `move_joints(angles)` | 6 个关节角度列表 | 关节空间运动 |
| `pose_check(x, y, z, ROLL, PITCH, YAW)` | 同 move_to | 检查目标位置是否可达 |
| `home()` | 无 | 回到初始位姿 |
| `shutdown()` | 无 | 清理退出 |

### 3.2 夹爪（GalaxeaG1Gripper）

```python
from rabo_robocap import GalaxeaG1Gripper

gripper = GalaxeaG1Gripper(robot_id=Config.LEFT_GRIPPER_ID, mode='sim')
```

| 方法 | 说明 |
|------|------|
| `set_position(value)` | 设置开合度（0.0=全闭，1.0=全开） |
| `grasp()` | 夹紧（等价于 set_position(0.5)） |
| `release()` | 松开（等价于 set_position(1.0)） |
| `shutdown()` | 清理退出 |

### 3.3 躯干（GalaxeaR1LiteTorso）

躯干可以上下升降，用于配合抓取和放置时的高度调整。

```python
from rabo_robocap import GalaxeaR1LiteTorso

torso = GalaxeaR1LiteTorso(robot_id=Config.TORSO_ID, mode='sim')
```

| 方法 | 说明 |
|------|------|
| `get_height()` | 获取当前高度（米） |
| `set_height(h)` | 设置高度 |
| `home()` | 回到初始高度 |
| `shutdown()` | 清理退出 |

---

## 四、坐标变换

### 4.1 坐标系关系

杯子的 3D 坐标由视觉系统给出，参考系是**底盘中心**。但机械臂的控制坐标系原点在**臂基座**，需要做坐标变换。

```
底盘中心 (chassis)
 ├── 左臂基座: 前方 0.09m, 左侧 0.335m, 高度 0.985m
 └── 右臂基座: 前方 0.09m, 右侧 0.335m, 高度 0.985m
```

### 4.2 变换公式

```python
# 底盘坐标 → 机械臂坐标
def chassis_to_arm(cup_x, cup_y, cup_z, use_left=True):
    y_offset = ARM_OFFSET_Y if use_left else -ARM_OFFSET_Y  # ±0.335m
    arm_x = cup_x - ARM_OFFSET_X - GRIPPER_LENGTH  # 减去前方偏移和夹爪补偿
    arm_y = cup_y - y_offset                        # 减去左右偏移
    arm_z = cup_z - ARM_OFFSET_Z                    # 减去高度偏移
    return arm_x, arm_y, arm_z
```

偏移参数（定义在 `config.py`）：

| 参数 | 值 | 说明 |
|------|-----|------|
| `ARM_OFFSET_X` | 0.09 m | 机械臂比底盘中心靠前 |
| `ARM_OFFSET_Y` | 0.335 m | 机械臂在底盘左右两侧 |
| `ARM_OFFSET_Z` | 0.985 m | 机械臂底座高度 |
| `GRIPPER_LENGTH` | -0.02 m | 夹爪长度补偿 |

---

## 五、开发步骤

### Step 1：测试硬件控制

先用测试脚本验证各硬件模块工作正常。

**测试机械臂工作空间：**

```bash
python3 test_arm.py
```

该脚本调用 `pose_check()` 检查目标位置是否可达，然后执行 `move_to()` 移动机械臂。

**测试躯干升降：**

```bash
python3 test_torso.py
```

该脚本读取当前高度并降低 0.3m，验证躯干控制是否正常。

### Step 2：视觉引导抓取

```bash
python3 demo_grab_cup.py
```

**完整流程：**

1. 订阅双目相机 ROS2 话题，等待图像数据
2. 调用 Lesson 2 的 `CupDetector` 检测杯子位置
3. 根据杯子的 y 坐标选择左臂或右臂
4. 坐标变换：底盘坐标 → 机械臂坐标
5. 执行抓取动作序列：
   - 机械臂移动到杯子上方（z = 0.15m）
   - 张开夹爪
   - 躯干下降 0.15m（让夹爪降到杯子高度）
   - 夹爪夹紧
   - 躯干抬升回原位
   - 机械臂收回到安全位置

### Step 3：放置杯子

```bash
python3 demo_place_cup.py [--right]
```

**放置流程：**

1. 机械臂移动到预设放置位置（通过关节角度控制）
2. 躯干下降 0.2m
3. 夹爪松开
4. 躯干恢复原高度
5. 夹爪关闭，机械臂回到初始位姿

**预设放置关节角：**

| 手臂 | 关节角度（6 个） |
|------|------------------|
| 左臂 | `[-0.33, 2.55, -1.20, -1.35, 0.33, 0.00]` |
| 右臂 | `[0.33, 2.55, -1.20, -1.35, 0.33, 0.00]` |

> 左右臂只有第一个关节角度（肩关节）符号相反，其余相同。

### Step 4：封装为 Serve 模块

`serve.py` 将抓取和放置逻辑封装为统一的 `Serve` 类，供 Lesson 4 集成调用。

```python
from serve import Serve

serve = Serve(
    torso_id=Config.TORSO_ID,
    left_arm_id=Config.LEFT_ARM_ID,
    right_arm_id=Config.RIGHT_ARM_ID,
    left_gripper_id=Config.LEFT_GRIPPER_ID,
    right_gripper_id=Config.RIGHT_GRIPPER_ID,
    left_cam_topic=Config.LEFT_CAM_TOPIC,
    right_cam_topic=Config.RIGHT_CAM_TOPIC,
    mode='sim',
)

# 视觉检测 + 自动抓取
success = serve.take_cup()

# 放置杯子
success = serve.place_cup(use_left=True)

serve.shutdown()
```

`Serve` 类内部自动管理 ROS2 节点和后台线程，对外只暴露 `take_cup()` 和 `place_cup()` 两个方法。

---

## 六、抓取策略分析

### 为什么用躯干升降而不是机械臂 Z 轴？

直接用机械臂在 Z 方向移动到杯子高度，可能会超出工作空间或产生奇异点。通过躯干升降来调整高度，让机械臂始终保持在舒适的工作范围内，动作更稳定。

### 为什么放置用关节角而不是笛卡尔坐标？

放置位置是固定的（桌面边缘），用预先调试好的关节角度可以保证动作可靠、可重复，避免逆运动学求解可能产生的多解或不可达问题。

### 左右臂选择逻辑

```
杯子在机器人左侧（y > 0）→ 左臂抓取
杯子在机器人右侧（y ≤ 0）→ 右臂抓取
```

选择同侧的手臂可以最大化工作空间利用率，减少跨越中线带来的碰撞风险。

---

## 七、项目结构

```
lesson3/
├── README.md              # 本教程
├── demo_grab_cup.py       # 视觉引导抓取 demo
├── demo_place_cup.py      # 放置杯子 demo
├── serve.py               # Serve 封装类（供 Lesson 4 调用）
├── test_arm.py            # 机械臂工作空间测试
└── test_torso.py          # 躯干升降测试
```

### 环境依赖

```bash
# rabo SDK（机械臂、夹爪、躯干控制）
pip install rabo-robocap

# 视觉检测（Lesson 2 的 cup_detector）
pip install opencv-python numpy onnxruntime
```

---

## 八、下一步

完成本课程后，你已经具备了：

- 机械臂、夹爪、躯干的控制能力
- 视觉引导的自动抓取流程
- 封装好的 `Serve` 模块

接下来进入 **Lesson 4**，将导航、视觉、机械臂和对话交互整合为完整的咖啡送餐机器人。
