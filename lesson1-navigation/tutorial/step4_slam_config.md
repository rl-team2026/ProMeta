# Step 4: SLAM 参数配置

## 学习目标

完成本步骤后，你将理解：
- SLAM 的基本原理
- SLAM Toolbox 的核心参数及其含义
- 如何针对特定机器人调整 SLAM 参数

---

## 4.1 思路：SLAM 原理简介

SLAM (Simultaneous Localization and Mapping) = 同步定位与建图。

机器人在未知环境中，需要**同时**解决两个问题：
- **定位**：我在地图上的什么位置？
- **建图**：周围环境长什么样？

这是一个"鸡生蛋、蛋生鸡"的问题——定位需要地图，建图需要位置。SLAM 通过迭代优化解决这个循环依赖。

### SLAM Toolbox 的工作流程

```
激光扫描 (/scan)  ──┐
                     ├──→ 扫描匹配 ──→ 位姿图优化 ──→ 地图 (/map)
里程计 (/odom)    ──┘         │                          │
                              │                          │
                              └── 回环检测 ←─────────────┘
```

1. **扫描匹配 (Scan Matching)**：将当前激光扫描与已有地图对齐，估计机器人位移
2. **位姿图优化 (Pose Graph Optimization)**：将所有历史位姿和约束关系构建成图，全局优化
3. **回环检测 (Loop Closure)**：当机器人回到以前走过的地方时，识别并修正累积漂移

---

## 4.2 关键参数讲解

### 坐标系配置

```yaml
slam_toolbox:
  ros__parameters:
    odom_frame: odom
    map_frame: map
    base_frame: base_link
    scan_topic: /scan
    mode: mapping
```

| 参数 | 值 | 说明 |
|------|----|------|
| `odom_frame` | `odom` | 里程计坐标系 |
| `map_frame` | `map` | 地图坐标系 |
| `base_frame` | `base_link` | 机器人本体坐标系 |
| `scan_topic` | `/scan` | 激光雷达话题 (桥接后的标准话题) |
| `mode` | `mapping` | 工作模式：建图 |

### 地图参数

```yaml
    resolution: 0.05
    max_laser_range: 8.0
    minimum_travel_distance: 0.2
    minimum_travel_heading: 0.2
```

| 参数 | 值 | 说明 |
|------|----|------|
| `resolution` | 0.05 | 地图分辨率：每个格子 5cm。越小越精细，但内存和计算量越大 |
| `max_laser_range` | 8.0m | 建图时使用的激光最大范围。虽然雷达能测 100m，但远处数据噪声大，限制到 8m 更可靠 |
| `minimum_travel_distance` | 0.2m | 至少移动 20cm 才插入新扫描。避免原地不动时反复添加重复数据 |
| `minimum_travel_heading` | 0.2rad | 至少旋转约 11.5° 才插入新扫描 |

> **为什么 `max_laser_range` 设为 8m 而不用最大值？** 激光雷达在远距离精度下降，使用过远的数据会降低建图质量。对于室内环境（餐厅），8m 通常足够覆盖到墙壁。

### 扫描匹配参数

```yaml
    link_match_minimum_response_fine: 0.35
    link_scan_maximum_distance: 1.5
    distance_variance_penalty: 0.5
    angle_variance_penalty: 1.0
    fine_search_angle_offset: 0.00349
    coarse_search_angle_offset: 0.349
    coarse_angle_resolution: 0.0349
    minimum_angle_penalty: 0.9
    minimum_distance_penalty: 0.5
    use_response_expansion: true
```

扫描匹配分两步：
1. **粗匹配**：在较大范围内搜索 (`coarse_search_angle_offset` = 0.349 rad ≈ 20°)
2. **精匹配**：在粗匹配结果附近精细搜索 (`fine_search_angle_offset` = 0.00349 rad ≈ 0.2°)

| 关键参数 | 说明 |
|----------|------|
| `link_match_minimum_response_fine` | 精匹配最低置信度 (0.35)。越高越严格，但可能漏匹配 |
| `link_scan_maximum_distance` | 两次扫描间最大距离 (1.5m)。超过此距离不尝试匹配 |
| `use_response_expansion` | 匹配失败时扩大搜索范围重试 |

### 回环检测参数

```yaml
    do_loop_closing: true
    loop_match_minimum_chain_size: 5
    loop_match_maximum_variance_coarse: 2.0
    loop_match_minimum_response_coarse: 0.5
    loop_match_minimum_response_fine: 0.6
    loop_search_maximum_distance: 4.0
    loop_search_space_dimension: 10.0
    loop_search_space_resolution: 0.05
    loop_search_space_smear_deviation: 0.03
```

| 参数 | 说明 |
|------|------|
| `do_loop_closing` | 开启回环检测。走回起点时自动修正地图 |
| `loop_match_minimum_chain_size` | 至少匹配连续 5 个扫描才认为回环成功，避免误检 |
| `loop_search_maximum_distance` | 在 4m 范围内搜索可能的回环 |
| `loop_match_minimum_response_fine` | 回环精匹配最低置信度 (0.6)，比普通匹配更严格 |

### 求解器参数

```yaml
    solver_plugin: solver_plugins::CeresSolver
    ceres_linear_solver: SPARSE_NORMAL_CHOLESKY
    ceres_preconditioner: SCHUR_JACOBI
    ceres_trust_strategy: LEVENBERG_MARQUARDT
    ceres_dogleg_type: TRADITIONAL_DOGLEG
    ceres_loss_function: HuberLoss
```

这些是位姿图优化的数学求解器配置。使用 Google 的 Ceres Solver 库进行非线性最小二乘优化。

> 初学者可以使用这些默认值，不需要修改。

### TF 和时间参数

```yaml
    transform_publish_period: 0.02
    tf_buffer_duration: 60.0
    transform_timeout: 0.5
    use_sim_time: false
```

| 参数 | 值 | 说明 |
|------|----|------|
| `transform_publish_period` | 0.02s | 发布 map→odom 变换的周期 (50Hz) |
| `tf_buffer_duration` | 60.0s | TF 缓存时长 |
| `transform_timeout` | 0.5s | 等待 TF 的超时时间 |
| `use_sim_time` | false | **关键！** 不使用仿真时间。因为 topic_bridge 已将时间戳改为系统时钟 |

---

## 4.3 代码编写

创建文件 `src/cafe_robot_nav/config/slam_toolbox.yaml`：

```yaml
# SLAM Toolbox Configuration
# Used for mapping mode with async_slam_toolbox_node

slam_toolbox:
  ros__parameters:
    # === Frame Configuration ===
    odom_frame: odom
    map_frame: map
    base_frame: base_link
    scan_topic: /scan

    # === Operation Mode ===
    mode: mapping

    # === Solver Parameters (Ceres) ===
    solver_plugin: solver_plugins::CeresSolver
    ceres_linear_solver: SPARSE_NORMAL_CHOLESKY
    ceres_preconditioner: SCHUR_JACOBI
    ceres_trust_strategy: LEVENBERG_MARQUARDT
    ceres_dogleg_type: TRADITIONAL_DOGLEG
    ceres_loss_function: HuberLoss

    # === Mapping Parameters ===
    resolution: 0.05
    max_laser_range: 8.0
    minimum_travel_distance: 0.2
    minimum_travel_heading: 0.2
    scan_buffer_size: 10
    scan_buffer_maximum_scan_distance: 10.0

    # === Scan Matching ===
    link_match_minimum_response_fine: 0.35
    link_scan_maximum_distance: 1.5
    distance_variance_penalty: 0.5
    angle_variance_penalty: 1.0
    fine_search_angle_offset: 0.00349
    coarse_search_angle_offset: 0.349
    coarse_angle_resolution: 0.0349
    minimum_angle_penalty: 0.9
    minimum_distance_penalty: 0.5
    use_response_expansion: true

    # === Correlation Search ===
    correlation_search_space_dimension: 0.5
    correlation_search_space_resolution: 0.01
    correlation_search_space_smear_deviation: 0.05

    # === Loop Closure ===
    do_loop_closing: true
    loop_match_minimum_chain_size: 5
    loop_match_maximum_variance_coarse: 2.0
    loop_match_minimum_response_coarse: 0.5
    loop_match_minimum_response_fine: 0.6
    loop_search_maximum_distance: 4.0
    loop_search_space_dimension: 10.0
    loop_search_space_resolution: 0.05
    loop_search_space_smear_deviation: 0.03

    # === TF ===
    transform_publish_period: 0.02
    tf_buffer_duration: 60.0
    transform_timeout: 0.5

    # === Message Queue ===
    scan_queue_size: 10
    map_update_interval: 2.0

    # === Time ===
    use_sim_time: false
```

---

## 4.4 验证

此步只创建了配置文件，将在下一步（run_mapping.py）中实际使用。

确认文件存在且格式正确：

```bash
# 检查 YAML 语法
python3 -c "import yaml; yaml.safe_load(open('src/cafe_robot_nav/config/slam_toolbox.yaml'))"
# 无报错即语法正确

# 查看文件
cat src/cafe_robot_nav/config/slam_toolbox.yaml
```

---

## 4.5 常见调优场景

| 场景 | 调整参数 | 方向 |
|------|----------|------|
| 地图有很多噪点 | 降低 `max_laser_range` | 例如改为 5.0 |
| 走廊地图歪斜 | 增大 `coarse_search_angle_offset` | 例如改为 0.5 |
| 回环不生效 | 降低 `loop_match_minimum_response_fine` | 例如改为 0.4 |
| 建图太慢 | 增大 `minimum_travel_distance` | 例如改为 0.5 |
| 地图精度不够 | 减小 `resolution` | 例如改为 0.03 |

---

## 本步总结

| 概念 | 说明 |
|------|------|
| SLAM 三步 | 扫描匹配 → 位姿图优化 → 回环检测 |
| 分辨率 | 0.05m/格，平衡精度和性能 |
| 激光范围 | 限制 8m，提高建图质量 |
| use_sim_time | false，与 topic_bridge 的时间戳策略配合 |

**下一步**：编写 `run_mapping.py`，启动建图流程。
