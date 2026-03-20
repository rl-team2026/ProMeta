# Lesson 1：SLAM 建图与自主导航

## 一、课程目标

一台咖啡厅服务机器人，首先要学会的就是"走路"——在复杂的室内环境中自主移动到指定位置，同时避开障碍物。

本课程的目标是让机器人具备两项基础能力：

1. **建图**：机器人在未知环境中边移动边构建地图（SLAM）
2. **导航**：在已有地图上，自主规划路径并移动到目标位置

**完成本课程后，你将获得：**

- 一套可工作的建图 + 导航系统
- 理解 SLAM、AMCL 定位、路径规划的基本原理
- 掌握 ROS2 Nav2 导航栈的使用方法
- 理解仿真器与导航栈之间的数据桥接设计

---

## 二、核心问题拆解

"让机器人自主导航"可以拆解为四个子问题：


| 子问题                       | 输入                       | 输出         | 解决方案      |
| ---------------------------- | -------------------------- | ------------ | ------------- |
| **感知**：周围有什么障碍物？ | 激光雷达数据               | 障碍物点云   | 激光扫描      |
| **建图**：环境长什么样？     | 激光 + 里程计              | 占据栅格地图 | SLAM Toolbox  |
| **定位**：我在地图的哪里？   | 激光 + 地图                | 机器人位姿   | AMCL 粒子滤波 |
| **规划**：怎么走过去？       | 地图 + 当前位置 + 目标位置 | 运动指令     | Nav2 规划器   |

建图是一次性的工作（只需做一次），导航是持续运行的。建图生成地图文件，导航加载地图文件使用。

---

## 三、SLAM 建图原理

### 3.1 什么是 SLAM？

SLAM（Simultaneous Localization and Mapping）= 同时定位与建图。

这是一个"鸡生蛋、蛋生鸡"的问题：

- 要定位，需要地图（知道周围环境才能判断自己在哪）
- 要建图，需要定位（知道自己在哪才能把观测放到正确位置）

SLAM 算法同时解决这两个问题，通过不断匹配新的激光扫描数据和已有地图，逐步构建出完整的环境地图。

### 3.2 占据栅格地图

SLAM 输出的地图是一张**占据栅格地图**（Occupancy Grid Map）——把环境划分成很多小格子（本项目中每格 5cm×5cm），每个格子标记为：

- **占据**（黑色）：有障碍物
- **空闲**（白色）：可通行
- **未知**（灰色）：还没探索过

最终保存为两个文件：

- `map.pgm`：灰度图片，就是地图本身
- `map.yaml`：元数据（分辨率、原点坐标等）

### 3.3 为什么不用视觉 SLAM？


| SLAM 方案         | 传感器      | 优点                   | 缺点                 |
| ----------------- | ----------- | ---------------------- | -------------------- |
| **激光 SLAM**     | 2D 激光雷达 | 精度高、稳定、计算量小 | 只有 2D 信息         |
| **视觉 SLAM**     | 相机        | 信息丰富、能建 3D 地图 | 计算量大、对光照敏感 |
| **激光+视觉融合** | 两者结合    | 最全面                 | 系统复杂             |

对于室内地面导航（不需要上下楼梯），2D 激光 SLAM 完全够用且最稳定，所以我们选择它。

---

## 四、自主导航原理

### 4.1 AMCL 定位

建好地图后，机器人怎么知道自己在地图的哪个位置？答案是 **AMCL**（自适应蒙特卡洛定位）。

原理：在地图上撒很多"粒子"（每个粒子代表一种可能的位置），然后：

1. 机器人每移动一步，所有粒子也跟着移动
2. 比较每个粒子位置上"应该看到的激光数据"和"实际看到的激光数据"
3. 匹配好的粒子权重增大，匹配差的减小
4. 重新采样（淘汰差的，复制好的）

经过几步后，粒子会收敛到机器人的真实位置。这就像你蒙着眼睛被带到一栋大楼里，通过摸墙壁和走几步，逐渐判断出自己在哪一层哪个房间。

### 4.2 路径规划

Nav2 使用两级规划：

- **全局规划器**（NavfnPlanner）：在地图上找从 A 到 B 的最短路径（类似导航软件规划路线）
- **局部规划器**（DWB Controller）：在跟踪全局路径的同时，实时避开突然出现的障碍物

```
                ┌──────────────────────┐
                │   全局规划器          │
                │  输入: 地图 + 目标    │
                │  输出: 全局路径       │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │   局部规划器          │
                │  输入: 全局路径 +     │
                │       实时激光数据    │
                │  输出: 速度指令       │
                │  (linear_x, angular_z)│
                └──────────┬───────────┘
                           │
                           ▼
                      机器人运动
```

**为什么用 NavfnPlanner 而不是更先进的 SmacPlanner2D？** NavfnPlanner 对定位误差更宽容——AMCL 收敛前可能有几厘米的定位偏差，NavfnPlanner 在这种情况下表现更稳定。

---

## 五、话题桥接：为什么需要 topic_bridge？

这是本项目中一个关键的工程设计。rabo 仿真器发布的话题格式和 Nav2 期望的格式**不完全兼容**，具体有三个问题：


| 问题           | rabo 的行为     | Nav2 的期望                 | topic_bridge 的处理            |
| -------------- | --------------- | --------------------------- | ------------------------------ |
| **时间戳**     | 使用仿真时间    | 需要系统时间                | 重写所有消息的时间戳为系统时钟 |
| **坐标系名称** | 自定义 frame_id | 标准名称（odom, base_link） | 重映射 frame_id                |
| **TF 树冲突**  | 发布完整 TF 树  | 只需要 odom→base_link      | 过滤 TF，只转发需要的变换      |

如果不做桥接，Nav2 会因为时间戳不同步而丢弃数据，或因为 TF 树冲突而定位失败。

**替代方案**：可以用 `use_sim_time=true` 让所有节点使用仿真时间，但这要求仿真器正确发布 `/clock` 话题，且所有节点都要配置该参数。重写时间戳是更简单可靠的方案。

---

## 六、系统架构

```
┌─────────────────────────────────────────────────────────┐
│                   用户层（你写的代码）                      │
│   run_mapping.py / run_navigation.py / run_goals.py     │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                    Nav2 导航栈                            │
│   SLAM Toolbox / AMCL / Planner / Controller / Costmap  │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                  topic_bridge.py                         │
│                                                         │
│   rabo scan  ──▶  /scan     （重写时间戳 + frame_id）   │
│   rabo odom  ──▶  /odom     （重写时间戳 + frame_id）   │
│   rabo TF    ──▶  /tf       （过滤 odom→base_link）     │
│   /nav2_cmd_vel  ──▶  rabo cmd_vel  （转发速度指令）    │
│                                                         │
│   + 发布静态 TF: base_link → laser_frame（激光雷达安装位置）│
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                   rabo 仿真环境                          │
│               差速驱动 + 激光雷达 + 里程计               │
└─────────────────────────────────────────────────────────┘
```

**坐标系关系（TF 树）**：

```
map → odom → base_link → laser_frame
 │              │              │
 │              │              └─ 激光雷达安装位置（前方 0.3m，高度 0.3m）
 │              └─ 里程计提供（会有累积漂移）
 └─ AMCL 定位提供（修正里程计漂移）
```

---

## 七、开发步骤

### Step 0：环境准备

```bash
# 安装 Nav2 导航栈 + SLAM + 键盘遥控
sudo apt install ros-jazzy-nav2-bringup ros-jazzy-navigation2 \
  ros-jazzy-slam-toolbox ros-jazzy-teleop-twist-keyboard
```

### Step 1：配置话题名称

rabo 仿真器的话题名称包含一个动态 namespace（每次创建仿真实例时不同）。需要先确认你的 namespace：

```bash
ros2 topic list
# 输出类似: /gs_xxxx/r03aaa8_tp_lid_xxx
# 其中 /gs_xxxx/ 就是 namespace
```

编辑 `src/cafe_robot_nav/scripts/config.py`，更新 namespace。或通过环境变量覆盖：

```bash
export SIM_NAMESPACE="/gs_xxxx/"
```

> **详细说明**：参见 `tutorial/step2_config.md`

### Step 2：建图（SLAM）

```bash
python3 run_mapping.py
```

脚本会依次启动三个组件：

1. **topic_bridge** — 桥接 rabo 话题到 Nav2 标准话题
2. **SLAM Toolbox** — 实时建图（通过 lifecycle 管理启动）
3. **teleop_twist_keyboard** — 键盘遥控（前台运行）

用键盘遥控机器人遍历整个环境：

```
        i           i: 前进    k: 停止    ,: 后退
   j    k    l      j: 左转    l: 右转
        ,           q/z: 增减最大速度
```

遍历完成后按 **Ctrl+C**，地图会自动保存到 `src/cafe_robot_nav/maps_temp/`。

**建图技巧**：

- 慢速移动（避免激光扫描匹配失败）
- 尽量走回头路形成闭环（提高地图一致性）
- 确保每个角落都扫描到

> **详细说明**：参见 `tutorial/step4_slam_config.md` 和 `tutorial/step5_mapping_script.md`

### Step 3：放置地图

检查建好的地图质量，确认无误后复制到导航目录：

```bash
cp src/cafe_robot_nav/maps_temp/map.yaml src/cafe_robot_nav/maps/
cp src/cafe_robot_nav/maps_temp/map.pgm  src/cafe_robot_nav/maps/
```

**为什么要手动复制？** 建图质量不一定每次都好（可能因为移动太快导致匹配偏移），先保存到临时目录让你人工检查，满意后再放到正式目录。

### Step 4：自主导航

```bash
python3 run_navigation.py
```

脚本启动完整的 Nav2 导航栈：

1. **topic_bridge** — 桥接话题
2. **map_server** — 加载地图
3. **AMCL** — 粒子滤波定位
4. **controller_server** — 局部路径跟踪
5. **planner_server** — 全局路径规划
6. **behavior_server** — 异常恢复行为
7. **bt_navigator** — 行为树协调器
8. **lifecycle_manager** — 自动激活所有节点

在另一个终端发送导航目标：

```bash
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 1.0, y: 2.0}}}}" \
  --feedback
```

> **详细说明**：参见 `tutorial/step6_nav2_config.md` 和 `tutorial/step7_navigation_script.md`

### Step 5：多目标导航

```bash
python3 run_goals.py
```

使用 `nav2_simple_commander` 的 Python API 发送多个导航目标，机器人会依次导航到每个位置。

脚本的关键设计：

- **动态初始位姿**：启动时从 `/odom` 话题读取当前位置设置为 AMCL 初始位姿，适应不同的启动位置
- **航向角转换**：将直观的角度值（如 90°）转为四元数（z=sin(θ/2), w=cos(θ/2)）
- **反馈监控**：实时打印导航进度和剩余距离

> **详细说明**：参见 `tutorial/step8_multi_goal.md`

---

## 八、关键设计决策


| 决策         | 选择                       | 原因                   | 替代方案                         |
| ------------ | -------------------------- | ---------------------- | -------------------------------- |
| 时间同步     | 重写时间戳                 | 不依赖仿真器 /clock    | use_sim_time=true                |
| TF 处理      | 过滤只转发 odom→base_link | 避免 TF 树冲突         | 完整转发（会冲突）               |
| 激光雷达坐标 | 独立 laser_frame + 静态 TF | 正确反映传感器安装位置 | 直接用 base_link（有偏移）       |
| 全局规划器   | NavfnPlanner               | 对定位误差宽容         | SmacPlanner2D（更优但更敏感）    |
| 导航速度     | 0.10 m/s                   | 保证 AMCL 有时间收敛   | 更快（可能定位丢失）             |
| 地图保存     | 先存 maps_temp/            | 人工检查质量再使用     | 直接覆盖 maps/（可能丢失好地图） |

---

## 九、优化方向


| 方向                 | 方法                                          | 预期效果             |
| -------------------- | --------------------------------------------- | -------------------- |
| **提高导航速度**     | 调大 DWB 的 max_vel_x，同时增大 AMCL 粒子数   | 更快到达但需更多计算 |
| **更好的避障**       | 使用 MPPI Controller 替代 DWB                 | 更平滑的轨迹         |
| **3D 导航**          | 用 3D 激光雷达 + 3D SLAM                      | 支持多层环境         |
| **动态障碍物**       | 添加 costmap 的 obstacle layer + 实时激光数据 | 避开移动的人/物体    |
| **与 Lesson 2 联动** | 用视觉检测到的杯子坐标作为导航目标            | 自动走到杯子旁边     |

---

## 十、项目结构

```
lesson1-navigation/
├── README.md                          # 本教程
├── run_mapping.py                     # 建图脚本
├── run_navigation.py                  # 导航脚本
├── run_goals.py                       # 多目标导航脚本
│
├── src/cafe_robot_nav/
│   ├── scripts/
│   │   ├── config.py                  # rabo 话题 & 机器人参数配置
│   │   └── topic_bridge.py            # rabo ↔ Nav2 话题桥接
│   ├── config/
│   │   ├── nav2_params.yaml           # Nav2 导航参数
│   │   └── slam_toolbox.yaml          # SLAM 建图参数
│   ├── maps/                          # 导航用地图（手动放入）
│   │   ├── map.yaml
│   │   └── map.pgm
│   └── maps_temp/                     # 建图输出（自动生成）
│
└── tutorial/                          # 分步骤详细教程
    ├── step1_overview.md              #   架构总览
    ├── step2_config.md                #   配置管理
    ├── step3_topic_bridge.md          #   话题桥接
    ├── step4_slam_config.md           #   SLAM 参数
    ├── step5_mapping_script.md        #   建图脚本详解
    ├── step6_nav2_config.md           #   Nav2 参数
    ├── step7_navigation_script.md     #   导航脚本详解
    └── step8_multi_goal.md            #   多目标导航
```

### 环境依赖

```bash
sudo apt install ros-jazzy-nav2-bringup ros-jazzy-navigation2 \
  ros-jazzy-slam-toolbox ros-jazzy-teleop-twist-keyboard
```

### 调试命令

```bash
# 检查话题是否正常
ros2 topic echo /scan --once
ros2 topic echo /odom --once

# 检查坐标系变换
ros2 run tf2_ros tf2_echo odom base_link
ros2 run tf2_ros tf2_echo map odom

# RViz 可视化
ros2 run rviz2 rviz2
```
