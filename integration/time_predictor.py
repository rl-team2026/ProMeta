"""
time_predictor.py — 概率时间预测 + 在线重规划模块

核心创新:
    1. 概率时间预测: 不是"要17.5s", 而是"P(30s内完成)=0.92"
    2. 机会约束调度: P(完成时间 ≤ deadline) ≥ 1-ε
    3. 在线重规划: 执行中持续预测, 超阈值则重规划
    4. 历史数据积累: 从仿真运行中自动收集耗时数据

数据来源:
    - Navigator.nav_to() 返回 NavigationResult.duration
    - Serve.take_cup() / place_cup() 的实际耗时
    - rabo.cc 仿真环境的仿真时间 (通过 /clock 话题)
    - RL 训练过程中的距离/速度估算

使用:
    from time_predictor import TimePredictor

    predictor = TimePredictor()
    predictor.load_history('time_history.json')

    # 概率预测
    prob = predictor.predict_completion_prob(
        subtasks=[('navigate', 'home', 'bar'),
                  ('grab', 'bar', 'bar'),
                  ('navigate', 'bar', 'table3'),
                  ('place', 'table3', 'table3')],
        deadline=30.0,
    )
    # prob = 0.92 → 高置信完成

    # 在线重规划检查
    should_replan = predictor.check_replan(
        remaining_tasks=[...],
        elapsed_time=12.5,
        deadline=30.0,
        confidence_threshold=0.7,
    )
"""

import json
import math
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ------------------------------------------------------------------ #
#  子任务耗时记录
# ------------------------------------------------------------------ #

@dataclass
class SubTaskRecord:
    """单次子任务耗时记录。"""
    action: str          # 'navigate', 'grab', 'place'
    from_loc: str        # 起始位置
    to_loc: str          # 目标位置
    duration: float      # 实际耗时 (秒)
    distance: float      # 导航距离 (米, 非导航为0)
    timestamp: float     # 记录时间戳


@dataclass
class SubTaskStats:
    """子任务统计信息。"""
    mean: float = 0.0
    std: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0
    count: int = 0
    samples: List[float] = field(default_factory=list)

    def update(self, value: float):
        self.samples.append(value)
        self.count = len(self.samples)
        self.mean = float(np.mean(self.samples))
        self.std = (float(np.std(self.samples, ddof=1))
                    if self.count > 1 else 0.0)
        self.min_val = min(self.samples)
        self.max_val = max(self.samples)

    def to_dict(self) -> dict:
        return {
            'mean': round(self.mean, 3),
            'std': round(self.std, 3),
            'min': round(self.min_val, 3),
            'max': round(self.max_val, 3),
            'count': self.count,
        }


# ------------------------------------------------------------------ #
#  障碍物检测信息
# ------------------------------------------------------------------ #

@dataclass
class ObstacleInfo:
    """障碍物检测信息。"""
    detected: bool = False
    distance: float = float('inf')       # 障碍物距离 (米)
    angle: float = 0.0                   # 障碍物角度 (弧度)
    in_path: bool = False                # 是否在行进路径上
    extra_time_estimate: float = 0.0     # 预估额外耗时 (秒)
    obstacle_type: str = 'unknown'       # 'laser_detected', 'time_inferred', 'nav_failed'
    description: str = ''                # 描述


# ------------------------------------------------------------------ #
#  障碍物检测器
# ------------------------------------------------------------------ #

class ObstacleDetector:
    """
    障碍物检测器。

    两种检测模式:
        1. 基于导航耗时推断 (始终可用, 无需额外传感器)
        2. 基于激光雷达检测 (需要 ROS2 环境, 可选)

    使用:
        detector = ObstacleDetector(laser_topic='/scan')
        detector.try_init_laser()

        # 基于耗时推断
        info = detector.infer_from_delay(predicted=10.0, actual=18.0)

        # 基于激光雷达
        info = detector.check_forward_obstacles()
    """

    SAFE_DISTANCE_RATIO = 5.0
    DELAY_THRESHOLD = 1.5

    def __init__(self, laser_topic: str = None, robot_radius: float = 0.22):
        self._laser_topic = laser_topic
        self._robot_radius = robot_radius
        self._scan_node = None
        self._scan_data = None
        self._scan_lock = threading.Lock()
        self._laser_available = False
        self._obstacle_history: List[ObstacleInfo] = []

    def try_init_laser(self) -> bool:
        """尝试初始化激光雷达订阅 (需要 ROS2 环境)。"""
        if not self._laser_topic:
            return False
        try:
            import rclpy
            if not rclpy.ok():
                return False
            from sensor_msgs.msg import LaserScan
            self._scan_node = rclpy.create_node('obstacle_detector_node')
            self._scan_node.create_subscription(
                LaserScan, self._laser_topic,
                self._scan_callback, 10)
            def _spin_scan():
                try:
                    rclpy.spin(self._scan_node)
                except RuntimeError:
                    pass
            spin_thread = threading.Thread(target=_spin_scan, daemon=True)
            spin_thread.start()
            self._laser_available = True
            print('[ObstacleDetector] 激光雷达订阅已启动')
            return True
        except Exception as e:
            print(f'[ObstacleDetector] 激光雷达初始化失败: {e}')
            return False

    def _scan_callback(self, msg):
        """激光雷达数据回调。"""
        with self._scan_lock:
            self._scan_data = msg

    def check_forward_obstacles(self, target_angle: float = 0.0,
                                 angle_tolerance: float = 0.5) -> ObstacleInfo:
        """
        检查行进方向上的障碍物 (基于激光雷达)。

        参数:
            target_angle: 行进方向角度 (弧度, 相对于机器人前方)
            angle_tolerance: 角度容差 (弧度)
        """
        if not self._laser_available:
            return ObstacleInfo(detected=False, description='激光雷达不可用')

        with self._scan_lock:
            scan = self._scan_data

        if scan is None:
            return ObstacleInfo(detected=False, description='无激光数据')

        safe_distance = self._robot_radius * self.SAFE_DISTANCE_RATIO
        min_dist_in_path = float('inf')
        min_angle_in_path = 0.0
        obstacle_count = 0

        angle_min = scan.angle_min
        angle_increment = scan.angle_increment

        for i, range_val in enumerate(scan.ranges):
            if range_val >= scan.range_max or range_val <= scan.range_min:
                continue

            angle = angle_min + i * angle_increment

            if abs(angle - target_angle) < angle_tolerance:
                obstacle_count += 1
                if range_val < min_dist_in_path:
                    min_dist_in_path = range_val
                    min_angle_in_path = angle

        if min_dist_in_path < safe_distance:
            extra_time = self._estimate_detour_time(min_dist_in_path)
            info = ObstacleInfo(
                detected=True,
                distance=min_dist_in_path,
                angle=min_angle_in_path,
                in_path=True,
                extra_time_estimate=extra_time,
                obstacle_type='laser_detected',
                description=f'路径上检测到障碍物, 距离{min_dist_in_path:.2f}m, '
                           f'预估额外耗时{extra_time:.1f}s',
            )
            self._obstacle_history.append(info)
            return info

        return ObstacleInfo(detected=False, description='前方路径畅通')

    def infer_from_delay(self, predicted_duration: float,
                          actual_duration: float) -> ObstacleInfo:
        """
        基于导航耗时推断障碍物。

        如果实际耗时超过预测的 DELAY_THRESHOLD 倍, 推断遇到了障碍物。
        """
        if actual_duration <= predicted_duration * self.DELAY_THRESHOLD:
            return ObstacleInfo(detected=False, description='导航耗时正常')

        extra_time = actual_duration - predicted_duration
        info = ObstacleInfo(
            detected=True,
            distance=0.0,
            extra_time_estimate=extra_time,
            in_path=True,
            obstacle_type='time_inferred',
            description=f'导航耗时异常: 预计{predicted_duration:.1f}s, '
                       f'实际{actual_duration:.1f}s, 推断遇到障碍物',
        )
        self._obstacle_history.append(info)
        return info

    def infer_from_nav_failure(self, from_loc: str, to_loc: str,
                                predicted_duration: float) -> ObstacleInfo:
        """基于导航失败推断严重障碍。"""
        info = ObstacleInfo(
            detected=True,
            distance=0.0,
            extra_time_estimate=predicted_duration * 2.0,
            in_path=True,
            obstacle_type='nav_failed',
            description=f'导航失败: {from_loc}→{to_loc}, 路径可能被完全阻断',
        )
        self._obstacle_history.append(info)
        return info

    def _estimate_detour_time(self, obstacle_distance: float) -> float:
        """估算绕行障碍物的额外耗时。"""
        detour_distance = 2 * self._robot_radius * math.pi / 2
        speed = TimePredictor.DEFAULT_NAV_SPEED
        return detour_distance / max(speed, 0.01)

    def get_obstacle_summary(self) -> dict:
        """获取障碍物检测摘要。"""
        return {
            'total_detected': len(self._obstacle_history),
            'laser_available': self._laser_available,
            'last_obstacle': (
                {'distance': self._obstacle_history[-1].distance,
                 'extra_time': self._obstacle_history[-1].extra_time_estimate,
                 'type': self._obstacle_history[-1].obstacle_type}
                if self._obstacle_history else None
            ),
        }

    def shutdown(self):
        """清理资源。"""
        if self._scan_node:
            try:
                self._scan_node.destroy_node()
            except Exception:
                pass
            self._scan_node = None
            self._laser_available = False


# ------------------------------------------------------------------ #
#  TimePredictor 核心类
# ------------------------------------------------------------------ #

class TimePredictor:
    """
    概率时间预测器。

    核心功能:
        1. 记录子任务耗时, 建立统计模型
        2. 概率预测: P(完成时间 ≤ deadline) = ?
        3. 机会约束: 是否满足 P(≤deadline) ≥ 1-ε
        4. 在线重规划: 执行中检测超时风险
    """

    # 默认耗时参数 (基于仿真环境的先验估计)
    DEFAULT_NAV_SPEED = 0.3       # 导航速度 (m/s)
    DEFAULT_GRAB_TIME = 3.5       # 抓取耗时 (秒)
    DEFAULT_PLACE_TIME = 3.0      # 放置耗时 (秒)
    DEFAULT_NAV_STD_RATIO = 0.15  # 导航耗时标准差比例

    def __init__(self, history_path: str = None):
        # 统计数据库: key = (action, from_loc, to_loc)
        self._stats: Dict[str, SubTaskStats] = defaultdict(SubTaskStats)
        self._all_records: List[SubTaskRecord] = []

        # 加载历史数据
        if history_path and os.path.exists(history_path):
            self.load_history(history_path)

    # -------------------------------------------------------------- #
    #  记录子任务耗时
    # -------------------------------------------------------------- #

    def record(self, action: str, from_loc: str, to_loc: str,
               duration: float, distance: float = 0.0):
        """记录一次子任务的耗时。"""
        record = SubTaskRecord(
            action=action, from_loc=from_loc, to_loc=to_loc,
            duration=duration, distance=distance,
            timestamp=time.time(),
        )
        self._all_records.append(record)

        key = self._make_key(action, from_loc, to_loc)
        self._stats[key].update(duration)

        # 也记录按 action 类型的聚合统计
        action_key = f'{action}:*'
        self._stats[action_key].update(duration)

    def record_navigation(self, from_loc: str, to_loc: str,
                          duration: float, distance: float):
        """记录导航耗时。"""
        self.record('navigate', from_loc, to_loc, duration, distance)

    def record_grab(self, duration: float):
        """记录抓取耗时。"""
        self.record('grab', 'bar', 'bar', duration, 0.0)

    def record_place(self, location: str, duration: float):
        """记录放置耗时。"""
        self.record('place', location, location, duration, 0.0)

    # -------------------------------------------------------------- #
    #  概率时间预测
    # -------------------------------------------------------------- #

    def predict_duration(self, action: str, from_loc: str,
                         to_loc: str, distance: float = None) -> Tuple[float, float]:
        """
        预测子任务耗时, 返回 (均值, 标准差)。

        优先使用历史数据, 无数据时使用先验估计。
        单次采样时添加默认不确定性 (std = mean × 20%), 避免概率调度退化为确定性。
        """
        key = self._make_key(action, from_loc, to_loc)
        route_stats = self._stats.get(key)
        action_stats = self._stats.get(f'{action}:*')

        if route_stats and route_stats.count >= 3:
            return route_stats.mean, max(route_stats.std,
                                         route_stats.mean * 0.1)

        if action == 'navigate' and distance is not None and distance > 0:
            time_per_meter = np.asarray([
                record.duration / record.distance
                for record in self._all_records
                if (record.action == 'navigate' and record.duration > 0
                    and record.distance > 0)
            ], dtype=float)
            if len(time_per_meter) >= 3:
                median_rate = float(np.median(time_per_meter))
                mad = float(np.median(np.abs(time_per_meter - median_rate)))
                robust_std = 1.4826 * mad
                if robust_std < 1e-6:
                    robust_std = float(np.std(time_per_meter, ddof=1))
                mean = distance * median_rate
                std = max(distance * robust_std, mean * 0.1)
                return mean, std

        if action_stats and action_stats.count >= 3:
            return action_stats.mean, max(action_stats.std,
                                          action_stats.mean * 0.1)

        if route_stats and route_stats.count >= 1:
            mean = route_stats.mean
            return mean, mean * self.DEFAULT_NAV_STD_RATIO

        # 先验估计
        if action == 'navigate':
            if distance is not None and distance > 0:
                mean = distance / self.DEFAULT_NAV_SPEED
            else:
                mean = 5.0
            std = mean * self.DEFAULT_NAV_STD_RATIO
            return mean, std
        elif action == 'grab':
            return self.DEFAULT_GRAB_TIME, 0.5
        elif action == 'place':
            return self.DEFAULT_PLACE_TIME, 0.4
        else:
            return 5.0, 1.0

    def predict_task_duration(self, subtasks: List[Tuple[str, str, str]],
                              distances: Dict = None) -> Tuple[float, float]:
        """
        预测一组子任务的总耗时, 返回 (总均值, 总标准差)。

        总耗时 = Σ 子任务耗时
        总均值 = Σ 均值
        总方差 = Σ 方差 (假设独立)
        总标准差 = √总方差
        """
        total_mean = 0.0
        total_var = 0.0

        for i, (action, from_loc, to_loc) in enumerate(subtasks):
            dist = None
            if distances and action == 'navigate':
                dist_key = f'{from_loc}->{to_loc}'
                dist = distances.get(dist_key)

            mean, std = self.predict_duration(action, from_loc, to_loc, dist)
            total_mean += mean
            total_var += std ** 2

        total_std = math.sqrt(total_var)
        return total_mean, total_std

    def predict_completion_prob(self, subtasks: List[Tuple[str, str, str]],
                                deadline: float,
                                distances: Dict = None,
                                elapsed: float = 0.0) -> float:
        """
        预测在 deadline 内完成的概率。

        P(完成时间 ≤ deadline) = Φ((deadline - elapsed - mean) / std)

        其中 Φ 是标准正态分布的 CDF。
        """
        remaining_time = deadline - elapsed
        if remaining_time <= 0:
            return 0.0

        total_mean, total_std = self.predict_task_duration(subtasks, distances)

        if total_std < 1e-6:
            return 1.0 if total_mean <= remaining_time else 0.0

        # 标准正态 CDF 近似
        z = (remaining_time - total_mean) / total_std
        prob = self._norm_cdf(z)
        return max(0.0, min(1.0, prob))

    def check_chance_constraint(self, subtasks: List[Tuple[str, str, str]],
                                deadline: float,
                                confidence: float = 0.9,
                                distances: Dict = None,
                                elapsed: float = 0.0) -> Tuple[bool, float, dict]:
        """
        检查机会约束: P(完成时间 ≤ deadline) ≥ confidence ?

        返回: (是否满足, 完成概率, 详细信息)
        """
        prob = self.predict_completion_prob(
            subtasks, deadline, distances, elapsed)
        total_mean, total_std = self.predict_task_duration(
            subtasks, distances)

        info = {
            'deadline': deadline,
            'elapsed': elapsed,
            'remaining': deadline - elapsed,
            'predicted_mean': round(total_mean, 2),
            'predicted_std': round(total_std, 2),
            'completion_prob': round(prob, 3),
            'confidence_threshold': confidence,
            'satisfied': prob >= confidence,
            'risk_level': self._risk_level(prob),
        }

        return prob >= confidence, prob, info

    # -------------------------------------------------------------- #
    #  在线重规划
    # -------------------------------------------------------------- #

    def check_replan(self, remaining_subtasks: List[Tuple[str, str, str]],
                     elapsed_time: float,
                     deadline: float,
                     confidence_threshold: float = 0.7,
                     distances: Dict = None) -> Tuple[bool, dict]:
        """
        检查是否需要重规划。

        触发条件: P(剩余任务在deadline内完成) < confidence_threshold
        """
        satisfied, prob, info = self.check_chance_constraint(
            remaining_subtasks, deadline, confidence_threshold,
            distances, elapsed_time)

        should_replan = not satisfied

        if should_replan:
            info['replan_reason'] = self._suggest_replan_reason(info)
            info['suggested_actions'] = self._suggest_replan_actions(info)

        return should_replan, info

    def _suggest_replan_reason(self, info: dict) -> str:
        """生成重规划原因。"""
        prob = info['completion_prob']
        remaining = info['remaining']
        predicted = info['predicted_mean']

        if prob < 0.3:
            return f'严重超时风险: 预计还需{predicted:.1f}s, 仅剩{remaining:.1f}s'
        elif prob < 0.5:
            return f'高超时风险: 完成概率仅{prob:.0%}'
        else:
            return f'中等风险: 完成概率{prob:.0%}, 低于阈值{info["confidence_threshold"]:.0%}'

    def _suggest_replan_actions(self, info: dict) -> List[str]:
        """生成重规划建议。"""
        actions = []
        prob = info['completion_prob']
        remaining = info['remaining']
        predicted = info['predicted_mean']

        if prob < 0.3:
            actions.append('放弃低优先级任务, 专注高优先级')
            actions.append('通知用户可能超时')
        elif prob < 0.5:
            actions.append('跳过回home步骤, 直接前往下一个目标')
            actions.append('合并同侧桌配送, 减少往返')
        else:
            actions.append('优化路径顺序, 优先送近的桌')

        if predicted > remaining * 1.5:
            actions.append('建议延长deadline或减少任务数')

        return actions

    # -------------------------------------------------------------- #
    #  辅助方法
    # -------------------------------------------------------------- #

    @staticmethod
    def _make_key(action: str, from_loc: str, to_loc: str) -> str:
        return f'{action}:{from_loc}->{to_loc}'

    @staticmethod
    def _norm_cdf(z: float) -> float:
        """标准正态分布 CDF 近似 (Abramowitz and Stegun)。"""
        if z < -8:
            return 0.0
        if z > 8:
            return 1.0
        t = 1.0 / (1.0 + 0.2316419 * abs(z))
        d = 0.3989422804014327
        p = d * math.exp(-z * z / 2.0) * (
            t * (0.3193815 + t * (-0.3565638 + t * (
                1.781478 + t * (-1.8212560 + t * 1.3302744)))))
        return 1.0 - p if z > 0 else p

    @staticmethod
    def _risk_level(prob: float) -> str:
        """风险等级。"""
        if prob >= 0.9:
            return 'safe'
        elif prob >= 0.7:
            return 'low_risk'
        elif prob >= 0.5:
            return 'medium_risk'
        elif prob >= 0.3:
            return 'high_risk'
        else:
            return 'critical'

    # -------------------------------------------------------------- #
    #  数据持久化
    # -------------------------------------------------------------- #

    def save_history(self, path: str):
        """保存历史数据到 JSON。"""
        data = {
            'stats': {k: v.to_dict() for k, v in self._stats.items()},
            'records': [
                {
                    'action': r.action,
                    'from_loc': r.from_loc,
                    'to_loc': r.to_loc,
                    'duration': r.duration,
                    'distance': r.distance,
                    'timestamp': r.timestamp,
                }
                for r in self._all_records[-1000:]  # 只保留最近1000条
            ],
        }
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_history(self, path: str):
        """Load records and rebuild all statistics from the raw samples."""
        if not os.path.exists(path):
            return
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self._stats = defaultdict(SubTaskStats)
        self._all_records = []
        raw_records = data.get('records', [])
        for rec in raw_records:
            record = SubTaskRecord(
                action=rec['action'],
                from_loc=rec['from_loc'],
                to_loc=rec['to_loc'],
                duration=rec['duration'],
                distance=rec.get('distance', 0),
                timestamp=rec.get('timestamp', 0),
            )
            self._all_records.append(record)
            self._stats[self._make_key(
                record.action, record.from_loc, record.to_loc)].update(
                    record.duration)
            self._stats[f'{record.action}:*'].update(record.duration)

        # Legacy files may contain summaries but no retained raw records.
        if not raw_records:
            for key, stats_dict in data.get('stats', {}).items():
                stats = SubTaskStats()
                stats.mean = float(stats_dict.get('mean', 0))
                stats.std = float(stats_dict.get('std', 0))
                stats.min_val = float(stats_dict.get('min', 0))
                stats.max_val = float(stats_dict.get('max', 0))
                stats.count = int(stats_dict.get('count', 0))
                self._stats[key] = stats

        print(f'[TimePredictor] 已加载 {len(self._all_records)} 条历史记录, '
              f'{len(self._stats)} 个统计项')

    def print_stats(self):
        """打印统计信息。"""
        print('\n=== 时间预测统计 ===')
        for key, stats in sorted(self._stats.items()):
            if stats.count > 0:
                print(f'  {key}: 均值={stats.mean:.2f}s, '
                      f'标准差={stats.std:.2f}s, '
                      f'样本数={stats.count}, '
                      f'范围=[{stats.min_val:.2f}, {stats.max_val:.2f}]')

    def get_stats_summary(self) -> dict:
        """获取统计摘要。"""
        nav_stats = {k: v for k, v in self._stats.items() if k.startswith('navigate')}
        grab_stats = {k: v for k, v in self._stats.items() if k.startswith('grab')}
        place_stats = {k: v for k, v in self._stats.items() if k.startswith('place')}

        return {
            'total_records': len(self._all_records),
            'nav_entries': len(nav_stats),
            'grab_entries': len(grab_stats),
            'place_entries': len(place_stats),
            'total_stats_keys': len(self._stats),
        }


# ------------------------------------------------------------------ #
#  在线重规划监控器
# ------------------------------------------------------------------ #

class ReplanMonitor:
    """
    在线重规划监控器。

    在任务执行过程中持续监控, 检测超时风险并触发重规划。

    工作流程:
        1. 任务开始前: 预测总耗时, 检查机会约束
        2. 每个子任务完成后: 更新已用时间, 重新预测剩余任务
        3. 如果 P(按时完成) < 阈值: 触发重规划
        4. 重规划: 调整任务顺序/跳过低优先级/通知用户
    """

    def __init__(self, predictor: TimePredictor,
                 confidence: float = 0.7,
                 check_interval: int = 1):
        self.predictor = predictor
        self.confidence = confidence
        self.check_interval = check_interval  # 每N个子任务检查一次

        self._deadline: Optional[float] = None
        self._start_time: Optional[float] = None
        self._completed_subtasks: int = 0
        self._replan_count: int = 0
        self._replan_history: List[dict] = []

    def start_mission(self, deadline: float):
        """开始任务, 设置 deadline。"""
        self._deadline = deadline
        self._start_time = time.time()
        self._completed_subtasks = 0
        self._replan_count = 0
        self._replan_history = []

    def extend_deadline(self, new_deadline: float):
        """延长 deadline, 但不重置已用时间计时器。
        用于 extend 重规划决策, 保持时间连续性。"""
        self._deadline = new_deadline

    def on_subtask_complete(self, remaining_subtasks: List[Tuple[str, str, str]],
                            distances: Dict = None) -> Optional[dict]:
        """
        子任务完成回调。

        返回 None 表示无需重规划, 返回 dict 表示需要重规划。
        """
        self._completed_subtasks += 1

        # 每隔 check_interval 个子任务检查一次
        if self._completed_subtasks % self.check_interval != 0:
            return None

        if self._deadline is None or self._start_time is None:
            return None

        elapsed = time.time() - self._start_time
        should_replan, info = self.predictor.check_replan(
            remaining_subtasks, elapsed, self._deadline,
            self.confidence, distances)

        if should_replan:
            self._replan_count += 1
            info['replan_id'] = self._replan_count
            info['elapsed'] = round(elapsed, 2)
            self._replan_history.append(info)
            return info

        return None

    def pre_mission_check(self, subtasks: List[Tuple[str, str, str]],
                          deadline: float,
                          distances: Dict = None) -> dict:
        """任务开始前的检查。"""
        satisfied, prob, info = self.predictor.check_chance_constraint(
            subtasks, deadline, self.confidence, distances, elapsed=0.0)
        return info

    def check_replan_with_obstacle(self, remaining_subtasks: List[Tuple[str, str, str]],
                                    elapsed_time: float,
                                    deadline: float,
                                    obstacle_info: 'ObstacleInfo',
                                    confidence_threshold: float = None,
                                    distances: Dict = None) -> Tuple[bool, dict]:
        """
        考虑障碍物额外耗时的重规划检查。

        将障碍物导致的额外耗时视为已用时间, 然后执行常规重规划检查。
        """
        adjusted_elapsed = elapsed_time + obstacle_info.extra_time_estimate
        should_replan, info = self.predictor.check_replan(
            remaining_subtasks, adjusted_elapsed, deadline,
            confidence_threshold or self.confidence, distances)

        info['obstacle_info'] = {
            'type': obstacle_info.obstacle_type,
            'distance': obstacle_info.distance,
            'extra_time': obstacle_info.extra_time_estimate,
            'in_path': obstacle_info.in_path,
            'description': obstacle_info.description,
        }
        info['original_elapsed'] = round(elapsed_time, 2)
        info['adjusted_elapsed'] = round(adjusted_elapsed, 2)

        if should_replan:
            self._replan_count += 1
            info['replan_id'] = self._replan_count
            info['replan_reason'] = self._obstacle_replan_reason(info, obstacle_info)
            info['suggested_actions'] = self._obstacle_replan_actions(info, obstacle_info)
            self._replan_history.append(info)

        return should_replan, info

    def _obstacle_replan_reason(self, info: dict, obstacle_info: 'ObstacleInfo') -> str:
        """生成障碍物触发的重规划原因。"""
        prob = info.get('completion_prob', 0)
        remaining = info['remaining']
        predicted = info['predicted_mean']
        extra = obstacle_info.extra_time_estimate

        if prob < 0.3:
            return (f'遇到障碍物, 严重超时风险: 预计还需{predicted:.1f}s'
                    f'(含绕行{extra:.1f}s), 仅剩{remaining:.1f}s')
        elif prob < 0.5:
            return (f'遇到障碍物, 高超时风险: 完成概率仅{prob:.0%}'
                    f'(绕行额外耗时{extra:.1f}s)')
        else:
            return (f'遇到障碍物, 中等风险: 完成概率{prob:.0%}'
                    f'(绕行额外耗时{extra:.1f}s)')

    def _obstacle_replan_actions(self, info: dict, obstacle_info: 'ObstacleInfo') -> List[str]:
        """生成障碍物触发的重规划建议。"""
        actions = []
        prob = info.get('completion_prob', 0)
        extra = obstacle_info.extra_time_estimate

        if prob < 0.3:
            actions.append('取消低优先级任务, 专注高优先级配送')
            actions.append(f'请求延长deadline至少{extra:.0f}秒')
        elif prob < 0.5:
            actions.append('跳过回home步骤, 直接前往下一个目标')
            actions.append(f'请求延长deadline约{extra:.0f}秒')
        else:
            actions.append('优化路径顺序, 减少绕行影响')

        actions.append('由高层决定是否继续执行')
        return actions

    @property
    def replan_count(self) -> int:
        return self._replan_count

    @property
    def replan_history(self) -> List[dict]:
        return self._replan_history

    def get_elapsed_time(self) -> float:
        """获取已用时间。"""
        if self._start_time is None:
            return 0.0
        return time.time() - self._start_time
