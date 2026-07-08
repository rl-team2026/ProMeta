# Manipulation：机械臂抓取与放置

## 一、课程目标

在 Vision 中，我们通过双目视觉获得了杯子的三维坐标。本课程的目标是让机器人用机械臂把杯子抓起来、送到目标位置后放下。

**完成本课程后，你将获得：**

- 理解底盘坐标到机械臂坐标的变换逻辑
- 掌握机械臂、夹爪、躯干的控制方法
- 一个封装好的 `Serve` 类，提供 `take_cup()` 和 `place_cup()` 两个接口

---

## 二、实现逻辑

### 2.1 整体流程

```
双目图像
  │
  ▼
CupDetector(cup_type='ice')
  │  输出: 杯子在底盘坐标系中的位置 (cup_x, cup_y, cup_z)
  │
  ▼
选择手臂: cup_y > 0 → 左臂，cup_y ≤ 0 → 右臂
  │
  ▼
坐标变换: 底盘坐标 → 机械臂坐标
  │
  ▼
抓取动作序列（6步）
  │
  ▼
放置动作序列（5步）
```

### 2.2 坐标变换

视觉系统输出的坐标参考系是**底盘中心**，但机械臂控制的参考系是**臂基座**。两个坐标系之间有固定偏移：

```
底盘中心 (0, 0, 0)
  ├── 左臂基座: (x+0.09, y+0.335, z+0.985)
  └── 右臂基座: (x+0.09, y-0.335, z+0.985)
```

变换公式：

```python
def _chassis_to_arm(cup_x, cup_y, cup_z, use_left=True):
    y_offset = 0.335 if use_left else -0.335
    arm_x = cup_x - 0.09 - (-0.02)   # 减去前方偏移，补偿夹爪长度
    arm_y = cup_y - y_offset          # 减去左右偏移
    arm_z = cup_z - 0.985             # 减去高度偏移
    return arm_x, arm_y, arm_z
```

偏移参数定义在 `config.py`：

| 参数 | 值 | 说明 |
|------|-----|------|
| `ARM_OFFSET_X` | 0.09 m | 机械臂比底盘中心靠前 |
| `ARM_OFFSET_Y` | 0.335 m | 机械臂在底盘左右两侧 |
| `ARM_OFFSET_Z` | 0.985 m | 机械臂底座高度 |
| `GRIPPER_LENGTH` | -0.02 m | 夹爪长度补偿 |

### 2.3 抓取动作序列（take_cup）

```
1. 机械臂移动到杯子正上方   arm.move_to(arm_x, arm_y, 0.15, 0, 0, 0)
2. 张开夹爪                 gripper.release()
3. 躯干下降 0.155m          torso.set_height(h - 0.155)
4. 夹爪夹紧                 gripper.grasp()
5. 躯干抬回原位             torso.home()
6. 机械臂收回安全位置       arm.move_to(0.2, ∓0.34, 0.25, 0, 0, 0)
```

**为什么用躯干升降？** 直接用机械臂在 Z 方向大幅移动可能超出工作空间。通过躯干升降调整高度，机械臂始终保持在舒适的工作范围内。

**手臂选择后会被记录**（`_last_use_left`），供 `place_cup()` 使用，确保取和放使用同一侧。

### 2.4 放置动作序列（place_cup）

```
1. 机械臂移动到预设放置位   arm.move_joints(joints)
2. 躯干下降 0.28m           torso.set_height(h - 0.28)
3. 松开夹爪                 gripper.release()
4. 躯干抬回原位             torso.home()
5. 夹爪关闭 + 手臂归位     gripper.grasp(); arm.home()
```

**放置用关节角而非笛卡尔坐标**，用预先调试好的角度避免逆运动学多解问题：

| 手臂 | 关节角度（6 个） |
|------|------------------|
| 左臂 | `[-0.33, 2.55, -1.20, -1.35, 0.33, 0.00]` |
| 右臂 | `[0.33, 2.55, -1.20, -1.35, 0.33, 0.00]` |

**默认使用 take_cup 同侧的臂**。`place_cup()` 不传参数时，自动使用 `take_cup()` 记录的 `_last_use_left`。

### 2.5 杯子类型支持

`Serve` 类通过 `cup_type` 参数选择检测模型：

```python
serve = Serve(..., cup_type='ice')   # 内部创建 CupDetector(cup_type='ice')
serve = Serve(..., cup_type='hot')   # 默认热杯
```

不同杯子类型有各自的 YOLO 模型、标定参数、置信度阈值和 X 方向补偿量，全部在 `CUP_TYPES` 注册表中管理（见 `vision/cup_detector/detector.py`）。

---

## 三、硬件控制 API

### 3.1 机械臂（GalaxeaA1X）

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

## 四、启动与调试

### 4.1 前置条件

1. rabo 仿真环境已启动
2. 环境变量已设置（`RABO_API_HOST`、`RDTP_USER_SCENE`）
3. 已安装依赖：`pip install rabo-robocap opencv-python numpy onnxruntime`

### 4.2 分步调试

建议按以下顺序逐步验证，确保每个环节独立工作：

**Step 1：测试躯干**

```bash
cd manipulation
python3 test_torso.py
```

验证躯干能正常升降。脚本会将躯干降低 0.3m。

**Step 2：测试机械臂**

```bash
python3 test_arm.py
```

验证机械臂能移动到指定位置。脚本先用 `pose_check()` 检查 `(0.6, -0.2, 0.1)` 是否可达，可达则执行 `move_to()`。

**Step 3：测试视觉引导抓取**

```bash
python3 demo_grab_cup.py
```

需要仿真中有杯子在相机视野内。脚本会：
- 订阅双目相机话题
- 每秒检测一次杯子位置（当前使用 `cup_type='ice'`）
- 检测到后自动选择左/右臂执行抓取

**Step 4：测试放置**

```bash
python3 demo_place_cup.py           # 默认左臂
python3 demo_place_cup.py --right   # 右臂
```

将手中杯子放到预设位置。

### 4.3 常见问题排查

**机械臂不动 / move_to 报错**

- 目标位置可能超出工作空间，先用 `pose_check()` 验证
- 检查 `config.py` 中的 arm ID 是否正确

**抓取位置偏移**

- 冰杯（半透明）的 X 方向有 -0.12m 补偿量，已内置在 `CUP_TYPES` 注册表中
- 如需微调补偿量，修改 `vision/cup_detector/detector.py` 中 `CUP_TYPES` 的第 4 个参数

**检测不到杯子**

- 冰杯置信度天然较低（~0.14），默认阈值已调为 0.05
- 确认杯子在双目相机视野范围内
- 用 `ros2 topic hz <相机话题>` 确认有图像数据

**放置用错了手**

- `place_cup()` 默认使用 `take_cup()` 同侧的臂
- 如果单独调用 `place_cup()` 没有经过 `take_cup()`，默认使用左臂
- 可手动指定：`place_cup(use_left=False)`

---

## 五、Serve 封装类

`serve.py` 将抓取和放置封装为统一接口，供 Integration 集成调用：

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
    cup_type='ice',        # 指定杯子类型
)

success = serve.take_cup()       # 视觉检测 + 自动选臂 + 抓取
success = serve.place_cup()      # 用同一侧臂放置

serve.shutdown()
```

`Serve` 内部自动管理 ROS2 节点和后台线程，对外只暴露三个方法：`take_cup()`、`place_cup()`、`shutdown()`。

---

## 六、项目结构

```
manipulation/
├── README.md              # 本教程
├── serve.py               # Serve 封装类（take_cup + place_cup）
├── demo_grab_cup.py       # 视觉引导抓取 demo（独立 ROS2 节点）
├── demo_place_cup.py      # 放置 demo
├── test_arm.py            # 机械臂可达性测试
└── test_torso.py          # 躯干升降测试
```

---

## 七、下一步

完成本课程后，你已经具备了视觉引导的自动抓取和放置能力。接下来进入 **Integration**，将导航、视觉、机械臂和对话交互整合为完整的咖啡送餐机器人。
