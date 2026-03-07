# Step 6: Nav2 导航参数配置

## 学习目标

完成本步骤后，你将理解：

- Nav2 导航栈的整体架构
- 各模块（AMCL、Planner、Controller、Costmap）的作用
- 关键参数的含义及调优方向

---

## 6.1 思路：Nav2 架构总览

Nav2 是 ROS2 的标准导航框架，由多个协作模块组成：

```
                    ┌──────────────────┐
                    │   BT Navigator   │  行为树导航器：协调整个导航流程
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
     ┌──────────────┐ ┌───────────┐ ┌──────────────┐
     │Planner Server│ │Controller │ │  Behavior    │
     │ 全局路径规划   │ │  Server   │ │   Server     │
     │              │ │ 局部轨迹跟踪│ │  恢复行为      │
     └──────┬───────┘ └─────┬─────┘ └──────────────┘
            │               │
            ▼               ▼
     ┌──────────────┐ ┌──────────────┐
     │Global Costmap│ │Local Costmap │
     │ 全局代价地图   │ │ 局部代价地图   │
     └──────────────┘ └──────────────┘

     ┌──────────────┐ ┌──────────────┐
     │  Map Server  │ │     AMCL     │
     │ 加载静态地图   │ │ 粒子滤波定位   │
     └──────────────┘ └──────────────┘
```

数据流：

1. **Map Server** 加载建图阶段保存的地图
2. **AMCL** 在地图上定位机器人（发布 `map → odom` TF）
3. **BT Navigator** 接收导航目标，协调规划和执行
4. **Planner Server** 在全局地图上规划从当前位置到目标的路径
5. **Controller Server** 跟踪路径，生成实时速度命令
6. **Behavior Server** 处理异常情况（卡住时旋转、后退等）

---

## 6.2 逐模块讲解

### AMCL — 粒子滤波定位

AMCL (Adaptive Monte Carlo Localization) 使用粒子滤波算法在已知地图上定位机器人。

**原理**：撒一堆 "粒子"（假设的机器人位置），每个粒子根据激光数据和里程计预测评分，高分粒子留下、低分粒子淘汰，逐渐收敛到真实位置。

```yaml
amcl:
  ros__parameters:
    use_sim_time: False

    # 运动模型噪声 (差速驱动)
    alpha1: 0.2        # 旋转引起的旋转噪声
    alpha2: 0.2        # 平移引起的旋转噪声
    alpha3: 0.2        # 平移引起的平移噪声
    alpha4: 0.2        # 旋转引起的平移噪声
    alpha5: 0.2        # 平移噪声 (仅全向)

    # 坐标系
    base_frame_id: "base_link"
    global_frame_id: "map"
    odom_frame_id: "odom"

    # 粒子数量
    max_particles: 2000    # 最大粒子数
    min_particles: 500     # 最小粒子数

    # 激光模型
    laser_model_type: "likelihood_field"
    laser_max_range: 100.0
    max_beams: 60          # 每次扫描用多少束激光

    # 更新条件
    update_min_d: 0.25     # 至少移动 25cm 才更新
    update_min_a: 0.2      # 至少旋转 0.2rad 才更新

    # 初始位姿
    set_initial_pose: false       # 由 run_goals.py 动态设置
    initial_pose_x: 0.0
    initial_pose_y: 0.0
    initial_pose_a: 0.0

    # TF
    transform_tolerance: 2.0
    scan_topic: /scan
```

> **初始位姿说明**：`set_initial_pose: false` 表示 AMCL 启动时不自动设置初始位姿。因为机器人启动位置不固定，我们在 `run_goals.py` 中从 `/odom` 读取当前位置，动态调用 `setInitialPose()` 来初始化 AMCL。如果写死为 `(0, 0)` 而机器人实际不在原点，AMCL 会认为机器人在障碍物内，导致 "Start occupied" 规划失败。

| 关键参数            | 说明                                                |
| ------------------- | --------------------------------------------------- |
| `alpha1-5`          | 运动模型噪声。越大 = 认为里程计越不准，粒子散布越广 |
| `max/min_particles` | 粒子数。更多 = 更准确但更耗 CPU                     |
| `laser_model_type`  | `likelihood_field` 比 `beam` 模型快且鲁棒           |
| `update_min_d/a`    | 避免静止时浪费计算资源                              |
| `set_initial_pose`  | `false` = 由程序动态设置，适合启动位置不固定的场景  |

### BT Navigator — 行为树导航器

行为树 (Behavior Tree) 协调导航的整个流程：规划路径 → 跟踪路径 → 遇到障碍物恢复。

```yaml
bt_navigator:
  ros__parameters:
    use_sim_time: False
    global_frame: map
    robot_base_frame: base_link
    odom_topic: /odom
    bt_loop_duration: 10
    default_server_timeout: 20
    wait_for_service_timeout: 1000
    action_server_result_timeout: 900.0
    navigators: ["navigate_to_pose"]
    navigate_to_pose:
      plugin: "nav2_bt_navigator::NavigateToPoseNavigator"
    error_code_names: ["compute_path_error_code", "follow_path_error_code"]
```


| 参数                           | 说明                                              |
| ------------------------------ | ------------------------------------------------- |
| `action_server_result_timeout` | 导航超时 (900s = 15 分钟)                         |
| `wait_for_service_timeout`     | 等待服务就绪的超时 (1000s，给 Lifecycle 充足时间) |

### Controller Server — 局部轨迹跟踪

Controller 负责实时跟踪全局路径，生成速度命令。我们使用 DWB (Dynamic Window Based) 局部规划器。

```yaml
controller_server:
  ros__parameters:
    controller_frequency: 20.0      # 控制频率 20Hz
    odom_topic: /odom

    # 进度检查
    progress_checker:
      plugin: "nav2_controller::SimpleProgressChecker"
      required_movement_radius: 0.1    # 20秒内至少移动 10cm
      movement_time_allowance: 20.0

    # 到达判定
    general_goal_checker:
      plugin: "nav2_controller::SimpleGoalChecker"
      xy_goal_tolerance: 0.1           # 位置误差 10cm 内算到达
      yaw_goal_tolerance: 0.15         # 角度误差 0.15rad 内算到达

    # DWB 局部规划器
    FollowPath:
      plugin: "dwb_core::DWBLocalPlanner"
      max_vel_x: 0.10                  # 最大前进速度 0.10 m/s
      max_vel_theta: 0.15              # 最大旋转速度 0.15 rad/s
      min_vel_x: 0.0
      max_speed_xy: 0.10
      acc_lim_x: 2.5                   # 线加速度限制
      acc_lim_theta: 3.2               # 角加速度限制
      sim_time: 3.0                    # 轨迹模拟时间 3秒
      vx_samples: 20                   # 线速度采样数
      vtheta_samples: 20               # 角速度采样数
```

> **为什么速度限制这么保守 (0.10 m/s)?** 在仿真环境中，过快的速度会导致里程计漂移增大、AMCL 定位丢失。建议先用低速调通，再逐步提高。

**DWB 评分标准**：

```yaml
      critics: ["RotateToGoal", "Oscillation", "BaseObstacle",
                "GoalAlign", "PathAlign", "PathDist", "GoalDist"]
      BaseObstacle.scale: 20.0     # 避障权重
      PathAlign.scale: 24.0        # 路径方向对齐
      GoalAlign.scale: 24.0        # 目标方向对齐
      PathDist.scale: 24.0         # 距路径距离
      GoalDist.scale: 24.0         # 距目标距离
      RotateToGoal.scale: 32.0     # 到达后转向目标朝向
```

DWB 采样多条候选轨迹，用这些评分标准打分，选最优的执行。

### Planner Server — 全局路径规划

使用 NavfnPlanner (Navigation Function Planner) 在全局代价地图上搜索路径。

```yaml
planner_server:
  ros__parameters:
    planner_plugins: ["GridBased"]
    GridBased:
      plugin: "nav2_navfn_planner::NavfnPlanner"
      tolerance: 0.5               # 目标容差 0.5m
      use_astar: false             # 使用 Dijkstra（更稳定）
      allow_unknown: true           # 允许穿越未知区域
```

> **为什么用 NavfnPlanner 而不是 SmacPlanner2D？** SmacPlanner2D 对起点代价值非常敏感——如果 AMCL 定位略有偏差，机器人被定位到高代价区域就会报 "Start occupied" 错误。NavfnPlanner 对此更宽容，能从高代价区域开始规划，更适合实际部署中的定位波动。

| 参数            | 说明                              |
| --------------- | --------------------------------- |
| `tolerance`     | 目标点容差，在 0.5m 内找到可达点即可 |
| `allow_unknown` | 允许规划经过灰色（未探索）区域    |
| `use_astar`     | false = Dijkstra，更稳定；true = A*，更快 |

### Costmap — 代价地图

代价地图将环境转化为"代价值"，让规划器知道哪里能走、哪里不能走。

**局部代价地图**（实时避障）：

```yaml
local_costmap:
  local_costmap:
    ros__parameters:
      global_frame: odom
      rolling_window: true           # 滚动窗口，跟随机器人移动
      width: 3                       # 3m × 3m 范围
      height: 3
      resolution: 0.05               # 5cm 分辨率
      footprint: "[[0.30, 0.35], [0.30, -0.35], [-0.18, -0.35], [-0.18, 0.35]]"
      plugins: ["voxel_layer", "inflation_layer"]
```

**全局代价地图**（路径规划）：

```yaml
global_costmap:
  global_costmap:
    ros__parameters:
      global_frame: map
      robot_radius: 0.10
      resolution: 0.05
      track_unknown_space: true
      plugins: ["static_layer", "inflation_layer"]
```

> **为什么全局 costmap 用 `robot_radius` 而不是 `footprint`？** 全局规划不需要精确的碰撞检测（那是局部 costmap 的工作）。使用较小的 `robot_radius: 0.10` 让全局规划器能在更窄的通道中找到路径，减少 "Start occupied" 错误。实际避障由局部 costmap 的精确 `footprint` 负责。

> **为什么全局 costmap 不加 obstacle_layer？** 如果加了 obstacle_layer，实时激光数据会在机器人附近标记障碍物（桌腿、椅子等）。当这些障碍物距离机器人中心 < `robot_radius` 时，规划器会认为起点不可通行（"Start occupied"），导致所有导航目标失败。全局规划只需要静态地图即可，动态避障交给 local costmap 的 voxel_layer 处理。

| 层 (Layer)       | 所在 costmap | 作用                               |
| ---------------- | ------------ | ---------------------------------- |
| `static_layer`   | global       | 从地图文件加载静态障碍物（墙壁等） |
| `voxel_layer`    | local        | 实时激光数据更新动态障碍物         |
| `inflation_layer` | 两者都有    | 在障碍物周围膨胀一圈安全距离       |

> **footprint** 定义机器人的形状轮廓 (四个角点坐标)。costmap 用它判断机器人是否与障碍物碰撞。

**膨胀层参数**：

```yaml
      inflation_layer:
        plugin: "nav2_costmap_2d::InflationLayer"
        cost_scaling_factor: 3.0     # 衰减速率 (全局), 值越大衰减越快
        inflation_radius: 0.55       # 膨胀半径 55cm
```

`inflation_radius` 决定了机器人与障碍物保持的最小安全距离。

> **为什么是 0.55m 而不是更大？** 如果膨胀半径过大（如 0.85m），咖啡馆中较窄的通道会被膨胀层完全封死，规划器报 "Start occupied" 错误。0.55m 在安全距离和可通行性之间取得平衡。
>
> **全局 costmap 的 `cost_scaling_factor: 3.0` 比局部的 `2.0` 更大**，让全局规划路径更贴近最优路线（代价衰减更快 = 远离障碍物的区域代价更低）。

### Behavior Server — 恢复行为

当机器人卡住时（进度检查失败），行为树会调用恢复行为：

```yaml
behavior_server:
  ros__parameters:
    behavior_plugins: ["spin", "backup", "drive_on_heading", "assisted_teleop", "wait"]
    spin:
      plugin: "nav2_behaviors::Spin"        # 原地旋转
    backup:
      plugin: "nav2_behaviors::BackUp"      # 后退
    wait:
      plugin: "nav2_behaviors::Wait"        # 等待
```

---

## 6.3 代码编写

创建文件 `src/cafe_robot_nav/config/nav2_params.yaml`：

由于文件较长，这里给出完整内容。建议对照上面的讲解逐段输入，加深理解。

```yaml
# Nav2 Parameters for Differential Drive Robot

amcl:
  ros__parameters:
    use_sim_time: False
    alpha1: 0.2
    alpha2: 0.2
    alpha3: 0.2
    alpha4: 0.2
    alpha5: 0.2
    base_frame_id: "base_link"
    beam_skip_distance: 0.5
    beam_skip_error_threshold: 0.9
    beam_skip_threshold: 0.3
    do_beamskip: false
    global_frame_id: "map"
    lambda_short: 0.1
    laser_likelihood_max_dist: 2.0
    laser_max_range: 100.0
    laser_min_range: -1.0
    laser_model_type: "likelihood_field"
    max_beams: 60
    max_particles: 2000
    min_particles: 500
    odom_frame_id: "odom"
    pf_err: 0.05
    pf_z: 0.99
    recovery_alpha_fast: 0.0
    recovery_alpha_slow: 0.0
    resample_interval: 1
    robot_model_type: "nav2_amcl::DifferentialMotionModel"
    save_pose_rate: 0.5
    sigma_hit: 0.2
    tf_broadcast: true
    transform_tolerance: 2.0
    update_min_a: 0.2
    update_min_d: 0.25
    z_hit: 0.5
    z_max: 0.05
    z_rand: 0.5
    z_short: 0.05
    scan_topic: /scan
    set_initial_pose: false
    initial_pose_x: 0.0
    initial_pose_y: 0.0
    initial_pose_a: 0.0
    always_reset_initial_pose: false

bt_navigator:
  ros__parameters:
    use_sim_time: False
    global_frame: map
    robot_base_frame: base_link
    odom_topic: /odom
    bt_loop_duration: 10
    default_server_timeout: 20
    wait_for_service_timeout: 1000
    action_server_result_timeout: 900.0
    navigators: ["navigate_to_pose"]
    navigate_to_pose:
      plugin: "nav2_bt_navigator::NavigateToPoseNavigator"
    error_code_names: ["compute_path_error_code", "follow_path_error_code"]

controller_server:
  ros__parameters:
    use_sim_time: False
    controller_frequency: 20.0
    min_x_velocity_threshold: 0.001
    min_y_velocity_threshold: 0.5
    min_theta_velocity_threshold: 0.001
    failure_tolerance: 0.3
    progress_checker_plugins: ["progress_checker"]
    goal_checker_plugins: ["general_goal_checker"]
    controller_plugins: ["FollowPath"]
    odom_topic: /odom

    progress_checker:
      plugin: "nav2_controller::SimpleProgressChecker"
      required_movement_radius: 0.1
      movement_time_allowance: 20.0

    general_goal_checker:
      stateful: True
      plugin: "nav2_controller::SimpleGoalChecker"
      xy_goal_tolerance: 0.1
      yaw_goal_tolerance: 0.15

    FollowPath:
      plugin: "dwb_core::DWBLocalPlanner"
      debug_trajectory_details: True
      min_vel_x: 0.0
      min_vel_y: 0.0
      max_vel_x: 0.10
      max_vel_y: 0.0
      max_vel_theta: 0.15
      min_speed_xy: 0.0
      max_speed_xy: 0.10
      min_speed_theta: 0.0
      acc_lim_x: 2.5
      acc_lim_y: 0.0
      acc_lim_theta: 3.2
      decel_lim_x: -2.5
      decel_lim_y: 0.0
      decel_lim_theta: -3.2
      vx_samples: 20
      vy_samples: 5
      vtheta_samples: 20
      sim_time: 3.0
      linear_granularity: 0.05
      angular_granularity: 0.025
      transform_tolerance: 0.5
      xy_goal_tolerance: 0.1
      trans_stopped_velocity: 0.25
      short_circuit_trajectory_evaluation: True
      stateful: True
      critics: ["RotateToGoal", "Oscillation", "BaseObstacle", "GoalAlign", "PathAlign", "PathDist", "GoalDist"]
      BaseObstacle.scale: 20.0
      PathAlign.scale: 24.0
      PathAlign.forward_point_distance: 0.1
      GoalAlign.scale: 24.0
      GoalAlign.forward_point_distance: 0.1
      PathDist.scale: 24.0
      GoalDist.scale: 24.0
      RotateToGoal.scale: 32.0
      RotateToGoal.slowing_factor: 5.0
      RotateToGoal.lookahead_time: -1.0

local_costmap:
  local_costmap:
    ros__parameters:
      use_sim_time: False
      update_frequency: 10.0
      publish_frequency: 5.0
      global_frame: odom
      robot_base_frame: base_link
      rolling_window: true
      width: 3
      height: 3
      resolution: 0.05
      footprint: "[[0.30, 0.35], [0.30, -0.35], [-0.18, -0.35], [-0.18, 0.35]]"
      plugins: ["voxel_layer", "inflation_layer"]
      inflation_layer:
        plugin: "nav2_costmap_2d::InflationLayer"
        cost_scaling_factor: 2.0
        inflation_radius: 0.55
      voxel_layer:
        plugin: "nav2_costmap_2d::VoxelLayer"
        enabled: True
        publish_voxel_map: True
        origin_z: 0.0
        z_resolution: 0.05
        z_voxels: 16
        max_obstacle_height: 2.0
        mark_threshold: 0
        observation_sources: scan
        scan:
          topic: /scan
          max_obstacle_height: 2.0
          clearing: True
          marking: True
          data_type: "LaserScan"
          raytrace_max_range: 3.0
          raytrace_min_range: 0.0
          obstacle_max_range: 2.5
          obstacle_min_range: 0.0
      always_send_full_costmap: True

global_costmap:
  global_costmap:
    ros__parameters:
      use_sim_time: False
      update_frequency: 1.0
      publish_frequency: 1.0
      global_frame: map
      robot_base_frame: base_link
      robot_radius: 0.10
      resolution: 0.05
      track_unknown_space: true
      plugins: ["static_layer", "inflation_layer"]
      static_layer:
        plugin: "nav2_costmap_2d::StaticLayer"
        map_subscribe_transient_local: True
      inflation_layer:
        plugin: "nav2_costmap_2d::InflationLayer"
        cost_scaling_factor: 3.0
        inflation_radius: 0.55
      always_send_full_costmap: True

planner_server:
  ros__parameters:
    use_sim_time: False
    expected_planner_frequency: 20.0
    planner_plugins: ["GridBased"]
    GridBased:
      plugin: "nav2_navfn_planner::NavfnPlanner"
      tolerance: 0.5
      use_astar: false
      allow_unknown: true

smoother_server:
  ros__parameters:
    use_sim_time: False
    smoother_plugins: ["simple_smoother"]
    simple_smoother:
      plugin: "nav2_smoother::SimpleSmoother"
      tolerance: 1.0e-10
      max_its: 1000
      do_refinement: True

behavior_server:
  ros__parameters:
    use_sim_time: False
    local_costmap_topic: local_costmap/costmap_raw
    global_costmap_topic: global_costmap/costmap_raw
    local_footprint_topic: local_costmap/published_footprint
    global_footprint_topic: global_costmap/published_footprint
    cycle_frequency: 10.0
    behavior_plugins: ["spin", "backup", "drive_on_heading", "assisted_teleop", "wait"]
    spin:
      plugin: "nav2_behaviors::Spin"
    backup:
      plugin: "nav2_behaviors::BackUp"
    drive_on_heading:
      plugin: "nav2_behaviors::DriveOnHeading"
    wait:
      plugin: "nav2_behaviors::Wait"
    assisted_teleop:
      plugin: "nav2_behaviors::AssistedTeleop"
    local_frame: odom
    global_frame: map
    robot_base_frame: base_link
    transform_tolerance: 0.5
    simulate_ahead_time: 2.0
    max_rotational_vel: 0.3
    min_rotational_vel: 0.1
    rotational_acc_lim: 1.0

waypoint_follower:
  ros__parameters:
    use_sim_time: False
    loop_rate: 20
    stop_on_failure: false
    action_server_result_timeout: 900.0
    waypoint_task_executor_plugin: "wait_at_waypoint"
    wait_at_waypoint:
      plugin: "nav2_waypoint_follower::WaitAtWaypoint"
      enabled: True
      waypoint_pause_duration: 200

velocity_smoother:
  ros__parameters:
    use_sim_time: False
    smoothing_frequency: 20.0
    scale_velocities: False
    feedback: "OPEN_LOOP"
    max_velocity: [0.10, 0.0, 0.15]
    min_velocity: [-0.10, 0.0, -0.15]
    max_accel: [2.5, 0.0, 3.2]
    max_decel: [-2.5, 0.0, -3.2]
    odom_topic: /odom
    odom_duration: 0.1
    deadband_velocity: [0.0, 0.0, 0.0]
    velocity_timeout: 1.0

collision_monitor:
  ros__parameters:
    use_sim_time: False
    base_frame_id: "base_link"
    odom_frame_id: "odom"
    cmd_vel_in_topic: "cmd_vel_smoothed"
    cmd_vel_out_topic: "cmd_vel"
    state_topic: "collision_monitor_state"
    transform_tolerance: 0.5
    source_timeout: 1.0
    base_shift_correction: True
    stop_pub_timeout: 2.0
    polygons: ["FootprintApproach"]
    FootprintApproach:
      type: "polygon"
      action_type: "approach"
      footprint_topic: "/local_costmap/published_footprint"
      time_before_collision: 1.2
      simulation_time_step: 0.1
      min_points: 6
      visualize: False
      enabled: True
    observation_sources: ["scan"]
    scan:
      type: "scan"
      topic: /scan
      enabled: True

docking_server:
  ros__parameters:
    use_sim_time: False
    controller_frequency: 50.0
    initial_perception_timeout: 5.0
    wait_charge_timeout: 5.0
    dock_approach_timeout: 30.0
    undock_linear_tolerance: 0.05
    undock_angular_tolerance: 0.1
    max_retries: 3
    base_frame: "base_link"
    fixed_frame: "odom"
    dock_backwards: false
    dock_prestaging_tolerance: 0.5
    dock_plugins: ['simple_charging_dock']
    simple_charging_dock:
      plugin: 'opennav_docking::SimpleChargingDock'
      docking_threshold: 0.05
      staging_x_offset: -0.7
      use_external_detection_pose: true
      use_battery_status: false
    docks: []
```

---

## 6.4 验证

此步只创建了配置文件，将在下一步（run_navigation.py）中实际使用。

```bash
# 验证 YAML 语法
python3 -c "import yaml; yaml.safe_load(open('src/cafe_robot_nav/config/nav2_params.yaml'))"
# 无报错即正确
```

---

## 6.5 常见调优场景


| 场景           | 调整参数                    | 方向                    |
| -------------- | --------------------------- | ----------------------- |
| 机器人走得太慢 | `max_vel_x`, `max_speed_xy` | 逐步增大，如 0.15, 0.20 |
| 离障碍物太近   | `inflation_radius`          | 增大，如 1.0            |
| 路径太绕远     | `cost_penalty`              | 减小，如 1.5            |
| 到达目标不精确 | `xy_goal_tolerance`         | 减小，如 0.05           |
| 经常误判为卡住 | `movement_time_allowance`   | 增大，如 30.0           |
| AMCL 定位不准  | `max_particles`             | 增大，如 5000           |

---

## 本步总结


| 模块         | 作用         | 关键参数                        |
| ------------ | ------------ | ------------------------------- |
| AMCL         | 在地图上定位 | `max_particles`, `alpha1-5`     |
| BT Navigator | 协调导航流程 | `action_server_result_timeout`  |
| Controller   | 局部轨迹跟踪 | `max_vel_x`, `sim_time`         |
| Planner      | 全局路径规划 | `tolerance`, `allow_unknown`    |
| Costmap      | 障碍物感知   | `inflation_radius`, `footprint` |
| Behavior     | 卡住时恢复   | `spin`, `backup`, `wait`        |

**下一步**：编写 `run_navigation.py`，启动完整的 Nav2 导航栈。
