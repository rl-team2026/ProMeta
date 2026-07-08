"""
rl_agent.py — 强化学习智能体（多杯携带 + 时空感知）

核心升级:
    1. 多杯携带: 机器人可同时携带最多2杯咖啡 (双臂)
    2. 空间感知: RL 学会距离、拓扑、最短路径
    3. 时间感知: RL 学会任务并行、减少往返、优化顺序
    4. 时空嵌入: 状态向量融合语义+空间+可达性信息

RL 问题建模:
    状态 (State, 58维):
        - 当前位置 one-hot (8维)
        - 携带杯1信息 (8维: cup_type_onehot[2] + target_onehot[6])
        - 携带杯2信息 (8维: 同上, 空手时全零)
        - 待配送桌位 (6维: table1-6 是否仍有任务)
        - 距离特征 (8维: 到各位置的归一化距离)
        - 空间嵌入 (16维: sinusoidal + zone encoding)
        - 元特征 (4维: 步数进度/待完成数/携带数/最近目标距离)

    动作 (Action):
        - 0-7: 选择下一个导航目标 (home, bar, table1-6)
        - 到达 bar 时自动抓取待配送的杯 (最多2杯)
        - 到达 table 时自动放置匹配的杯

    奖励 (Reward):
        - 完成配送: +20
        - 多杯配送空间效率奖励: +5 (连续送同侧桌)
        - 顺路奖励: +3 (目标在附近)
        - 时间代价: -距离/10
        - 无效动作: -5
        - 全部完成效率奖励: +10

关键实验结论:
    单杯约束下, 总距离与顺序无关 (每次必须回吧台)
    多杯约束下, RL 可学会空间优化:
      - 同侧桌连续送 (table2→table3, 距离3.65m vs 绕吧台6.18m, 节省40%)
      - 减少往返吧台次数
      - 优先送近的桌, 再送远的桌

使用:
    python rl_agent.py --mode train --episodes 1000
    python rl_agent.py --mode eval
"""

import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print('[RL] 警告: PyTorch 未安装，RL 功能不可用。请运行: pip install torch')

try:
    import gymnasium as gym
    from gymnasium import spaces
    HAS_GYM = True
except ImportError:
    HAS_GYM = False
    print('[RL] 警告: Gymnasium 未安装，请运行: pip install gymnasium')


# ------------------------------------------------------------------ #
#  任务数据结构
# ------------------------------------------------------------------ #

@dataclass
class DeliveryTask:
    """配送任务。"""
    task_id: int
    cup_type: str          # 'hot' 或 'ice'
    target_table: int      # 1-6
    completed: bool = False
    deadline: float = 0.0  # 任务截止时间 (0=无截止)

    @property
    def target_name(self) -> str:
        return f'table{self.target_table}'

    @property
    def cup_type_idx(self) -> int:
        return 1 if self.cup_type == 'hot' else 2


# ------------------------------------------------------------------ #
#  Cafe RL 环境 (多杯携带版)
# ------------------------------------------------------------------ #

class CafeRLEnv:
    """
    咖啡厅配送任务的强化学习环境 (多杯携带版)。

    核心升级:
        - 机器人可同时携带最多 MAX_CARRIED 杯咖啡
        - 在吧台可连续抓取多杯
        - 在桌旁可放置匹配的杯, 然后继续送下一杯
        - 空间效率奖励: 连续送同侧桌获得额外奖励
        - 时间感知: 任务紧迫度随步数增加
    """

    LOCATION_NAMES = ['home', 'bar', 'table1', 'table2',
                      'table3', 'table4', 'table5', 'table6']
    NUM_LOCATIONS = 8
    MAX_CARRIED = 2  # 最多携带2杯 (双臂)

    # 位置坐标 (与 points.txt 一致)
    LOCATION_COORDS = {
        'home': (5.0, -7.0),
        'bar': (2.55, -3.0),
        'table1': (1.35, -5.75),
        'table2': (1.35, -1.85),
        'table3': (1.35, 1.8),
        'table4': (-2.25, 1.8),
        'table5': (-2.25, -1.85),
        'table6': (-2.25, -5.75),
    }

    # 空间聚类: 同侧桌在空间上更近, 适合连续配送
    # 左侧 (x=1.35): table1, table2, table3
    # 右侧 (x=-2.25): table4, table5, table6
    SPATIAL_CLUSTERS = {
        'left': ['table1', 'table2', 'table3'],
        'right': ['table4', 'table5', 'table6'],
    }

    def __init__(self, scene_model=None, max_steps: int = 80):
        self.scene_model = scene_model
        self.max_steps = max_steps
        self.current_loc = 'home'
        self.carried_cups: List[Tuple[int, str, int]] = []
        self.tasks: List[DeliveryTask] = []
        self.step_count = 0
        self.total_distance = 0.0
        self.elapsed_time = 0.0
        self.NAV_SPEED = 0.3
        self.GRAB_TIME = 3.5
        self.PLACE_TIME = 3.0
        self.completed_count = 0
        self._last_delivery_loc: Optional[str] = None
        self.trip_count = 0
        self._in_trip = False

        # 距离矩阵 (预计算)
        self._dist_matrix = np.zeros((self.NUM_LOCATIONS, self.NUM_LOCATIONS))
        for i, ni in enumerate(self.LOCATION_NAMES):
            for j, nj in enumerate(self.LOCATION_NAMES):
                if i != j:
                    xi, yi = self.LOCATION_COORDS[ni]
                    xj, yj = self.LOCATION_COORDS[nj]
                    self._dist_matrix[i][j] = math.sqrt(
                        (xi - xj) ** 2 + (yi - yj) ** 2)

        # 状态/动作维度 (61维基础 + 3维时间感知 = 64维)
        self.state_dim = 64
        self.action_dim = self.NUM_LOCATIONS

    def reset(self, tasks: List[DeliveryTask] = None,
              num_tasks: int = 1) -> np.ndarray:
        """重置环境。"""
        self.current_loc = 'home'
        self.carried_cups = []
        self.step_count = 0
        self.total_distance = 0.0
        self.elapsed_time = 0.0
        self.completed_count = 0
        self._last_delivery_loc = None
        self.trip_count = 0
        self._in_trip = False

        if tasks:
            self.tasks = [DeliveryTask(
                task_id=t.task_id, cup_type=t.cup_type,
                target_table=t.target_table, completed=False,
                deadline=t.deadline,
            ) for t in tasks]
        else:
            self.tasks = self._generate_tasks(num_tasks)

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """执行一步动作。"""
        self.step_count += 1
        target_loc = self.LOCATION_NAMES[action]
        reward = 0.0
        info = {'action_name': target_loc, 'events': [],
                'carried': len(self.carried_cups)}
        _just_delivered_task_id = None  # 记录本步刚配送的任务ID

        # ── 导航代价 (核心: 距离惩罚必须足够强) + 真实时间累计 ──
        dist = self._get_distance(self.current_loc, target_loc)
        nav_cost = -dist / 3.0
        reward += nav_cost
        self.total_distance += dist
        self.elapsed_time += dist / max(self.NAV_SPEED, 0.01)

        # ── 原地踏步惩罚 ──
        if target_loc == self.current_loc:
            reward -= 5.0
            info['events'].append('stay_penalty')

        # ── 携带杯时回吧台惩罚 (即使未满载也不应回吧台) ──
        if target_loc == 'bar' and len(self.carried_cups) > 0:
            reward -= 8.0
            info['events'].append('bar_with_cups_penalty')

        # ── 携带杯时回 home 惩罚 ──
        if target_loc == 'home' and len(self.carried_cups) > 0:
            reward -= 8.0
            info['events'].append('home_with_cup_penalty')

        # ── 空手时去桌旁惩罚 (桌旁无操作可做) ──
        if target_loc.startswith('table') and len(self.carried_cups) == 0:
            has_pending_at_table = any(
                not t.completed and t.target_table == int(target_loc.replace('table', ''))
                for t in self.tasks
            )
            if not has_pending_at_table:
                reward -= 3.0
                info['events'].append('empty_table_penalty')

        self.current_loc = target_loc

        # ── 在吧台: 自动抓取待配送的杯 (最多 MAX_CARRIED 杯, 空间感知排序) ──
        if target_loc == 'bar':
            grabbed = 0
            pending_tasks = sorted(
                [t for t in self.tasks
                 if not t.completed
                 and not any(c[0] == t.task_id for c in self.carried_cups)],
                key=lambda t: 0 if f'table{t.target_table}' in self.SPATIAL_CLUSTERS['left'] else 1)
            for task in pending_tasks:
                if task.completed:
                    continue
                already_carried = any(c[0] == task.task_id for c in self.carried_cups)
                if already_carried:
                    continue
                if len(self.carried_cups) >= self.MAX_CARRIED:
                    break
                self.carried_cups.append(
                    (task.task_id, task.cup_type, task.target_table))
                info['events'].append(f'grab_{task.cup_type}_table{task.target_table}')
                reward += 2.0
                grabbed += 1
                self.elapsed_time += self.GRAB_TIME

            # ── Trip 计数 + Batching 奖励 ──
            if grabbed > 0:
                if not self._in_trip:
                    self.trip_count += 1
                    self._in_trip = True
                if len(self.carried_cups) == self.MAX_CARRIED:
                    reward += 8.0
                    info['events'].append('full_load_batching_bonus')
                elif len(self.carried_cups) > 1:
                    reward += 4.0
                    info['events'].append('multi_cup_batching_bonus')

            if grabbed == 0 and len(self.carried_cups) == 0:
                reward -= 5.0
                info['events'].append('no_task_to_grab')

        # ── 在桌旁: 自动放置匹配的杯 ──
        elif target_loc.startswith('table'):
            table_num = int(target_loc.replace('table', ''))
            placed = False
            for i, (tid, ctype, ttable) in enumerate(self.carried_cups):
                if ttable == table_num:
                    for task in self.tasks:
                        if task.task_id == tid and not task.completed:
                            task.completed = True
                            self.completed_count += 1
                            self.carried_cups.pop(i)
                            reward += 25.0
                            info['events'].append(f'deliver_table{table_num}')
                            self.elapsed_time += self.PLACE_TIME
                            placed = True
                            _just_delivered_task_id = tid  # 记录刚配送的任务

                            # ── 空间效率奖励: 连续送同侧桌 (核心奖励) ──
                            if self._last_delivery_loc and self._same_side(
                                    self._last_delivery_loc, target_loc):
                                reward += 8.0
                                info['events'].append('spatial_efficiency_bonus')

                            # ── 多杯携带配送奖励 (仅同侧时给) ──
                            if self._last_delivery_loc and not self._same_side(
                                    self._last_delivery_loc, target_loc):
                                reward += 2.0
                                info['events'].append('multi_cup_cross_side_bonus')

                            self._last_delivery_loc = target_loc

                            if len(self.carried_cups) == 0:
                                self._in_trip = False

                            break
                    break
            if not placed and len(self.carried_cups) > 0:
                reward -= 5.0
                info['events'].append('wrong_table')

        # ── 回到待命点 ──
        elif target_loc == 'home':
            if len(self.carried_cups) == 0 and self._all_completed():
                reward += 15.0
                info['events'].append('all_done_home')
            elif len(self.carried_cups) > 0:
                reward -= 8.0
                info['events'].append('home_with_cup')

        # ── 时间感知: deadline 奖惩 (基于真实时间) ──
        for task in self.tasks:
            if not task.completed and task.deadline > 0:
                remaining_time = task.deadline - self.elapsed_time
                total_time = task.deadline
                if total_time > 0:
                    urgency = 1.0 - max(0, remaining_time) / total_time
                else:
                    urgency = 1.0

                if remaining_time < 0:
                    reward -= 50.0 * min(1.0 + abs(remaining_time) / 10.0, 5.0)
                    info['events'].append('deadline_missed')
                elif remaining_time < 5.0:
                    reward -= 20.0
                    info['events'].append('deadline_critical')
                elif urgency > 0.7:
                    reward -= 8.0
                    info['events'].append('deadline_approaching')

        # ── 按时配送奖励 (只检查刚配送的任务, 基于真实时间) ──
        #    奖励值 ≥ 配送奖励(+25), 使时间感知与空间效率同等重要
        if _just_delivered_task_id is not None:
            for task in self.tasks:
                if task.task_id == _just_delivered_task_id and task.deadline > 0:
                    if self.elapsed_time <= task.deadline:
                        time_margin = (task.deadline - self.elapsed_time) / task.deadline
                        reward += 50.0 * (1.0 + time_margin)
                        info['events'].append('deadline_satisfied_bonus')
                    else:
                        info['events'].append(f'deadline_missed_{task.target_name}')
                    break

        # ── 终止条件 ──
        done = self._all_completed() or self.step_count >= self.max_steps

        if done and self._all_completed():
            # 效率奖励: 距离越短奖励越高
            optimal_dist = self._estimate_optimal_distance()
            if optimal_dist > 0:
                dist_ratio = optimal_dist / max(self.total_distance, 0.1)
                dist_ratio = min(dist_ratio, 1.0)
                efficiency_bonus = dist_ratio * 20.0
            else:
                efficiency_bonus = max(
                    0, (self.max_steps - self.step_count) / self.max_steps) * 15.0
            reward += efficiency_bonus
            info['events'].append(f'efficiency_bonus_{efficiency_bonus:.1f}')

        # ── 超时未完成惩罚 ──
        if done and not self._all_completed():
            reward -= 15.0
            info['events'].append('timeout_penalty')

        info['total_distance'] = self.total_distance
        info['completed'] = self.completed_count
        info['total_tasks'] = len(self.tasks)
        info['carried_count'] = len(self.carried_cups)
        info['trip_count'] = self.trip_count

        return self._get_state(), reward, done, info

    def _get_state(self) -> np.ndarray:
        """获取当前状态向量 (61维)。"""
        n = self.NUM_LOCATIONS

        # 1. 当前位置 one-hot (8维)
        loc_onehot = np.zeros(n, dtype=np.float32)
        i = self.LOCATION_NAMES.index(self.current_loc)
        loc_onehot[i] = 1.0

        # 2. 携带杯1信息 (8维: cup_type_onehot[2] + target_onehot[6])
        cup1_feat = np.zeros(8, dtype=np.float32)
        if len(self.carried_cups) >= 1:
            _, ctype, ttable = self.carried_cups[0]
            cup1_feat[0 if ctype == 'hot' else 1] = 1.0
            cup1_feat[2 + min(ttable - 1, 5)] = 1.0

        # 3. 携带杯2信息 (8维)
        cup2_feat = np.zeros(8, dtype=np.float32)
        if len(self.carried_cups) >= 2:
            _, ctype, ttable = self.carried_cups[1]
            cup2_feat[0 if ctype == 'hot' else 1] = 1.0
            cup2_feat[2 + min(ttable - 1, 5)] = 1.0

        # 4. 托盘容量约束: current_load one-hot (3维: 0杯/1杯/满载2杯)
        #    这是论文中"物理容量约束"的核心状态特征
        #    满载时必须配送, 不能再取杯 → 强制 batching
        load_onehot = np.zeros(self.MAX_CARRIED + 1, dtype=np.float32)
        load_onehot[min(len(self.carried_cups), self.MAX_CARRIED)] = 1.0

        # 5. 待配送桌位 (6维: table1-6 是否仍有任务)
        pending_tables = np.zeros(6, dtype=np.float32)
        for task in self.tasks:
            if not task.completed:
                pending_tables[task.target_table - 1] = 1.0

        # 6. 距离特征 (8维: 到各位置的归一化距离)
        dist_features = np.zeros(n, dtype=np.float32)
        max_dist = np.max(self._dist_matrix) + 1e-8
        dist_features = self._dist_matrix[i] / max_dist

        # 7. 空间嵌入 (16维)
        spatial_emb = np.zeros(16, dtype=np.float32)
        if self.scene_model:
            spatial_emb = self.scene_model.get_spatial_embedding(self.current_loc)

        # 8. 元特征 (4维)
        step_progress = self.step_count / self.max_steps
        pending_count = sum(1 for t in self.tasks if not t.completed) / max(len(self.tasks), 1)
        carried_ratio = len(self.carried_cups) / self.MAX_CARRIED
        nearest_pending_dist = 0.0
        for task in self.tasks:
            if not task.completed:
                d = self._get_distance(self.current_loc, task.target_name)
                if nearest_pending_dist == 0 or d < nearest_pending_dist:
                    nearest_pending_dist = d
        nearest_pending_dist /= (max_dist + 1e-8)
        meta_features = np.array([
            step_progress, pending_count, carried_ratio, nearest_pending_dist
        ], dtype=np.float32)

        # 9. 时间感知特征 (3维: deadline紧迫度 + 最小剩余时间 + 超时风险)
        #    基于真实时间 (elapsed_time), 而非步数
        deadline_urgency = 0.0
        min_remaining = 1.0
        overtime_risk = 0.0
        for task in self.tasks:
            if not task.completed and task.deadline > 0:
                remaining = (task.deadline - self.elapsed_time) / task.deadline
                remaining = max(0.0, min(1.0, remaining))
                urgency = 1.0 - remaining
                deadline_urgency = max(deadline_urgency, urgency)
                min_remaining = min(min_remaining, remaining)
                if remaining < 0.2:
                    overtime_risk = max(overtime_risk, 1.0 - remaining / 0.2)
        time_features = np.array([
            deadline_urgency, min_remaining, overtime_risk
        ], dtype=np.float32)

        # 拼接: 8 + 8 + 8 + 3 + 6 + 8 + 16 + 4 + 3 = 64维
        return np.concatenate([
            loc_onehot, cup1_feat, cup2_feat, load_onehot,
            pending_tables, dist_features, spatial_emb, meta_features,
            time_features,
        ])

    def _get_distance(self, from_loc: str, to_loc: str) -> float:
        """获取两点间距离。"""
        if self.scene_model:
            return self.scene_model.get_distance(from_loc, to_loc)
        i = self.LOCATION_NAMES.index(from_loc)
        j = self.LOCATION_NAMES.index(to_loc)
        return float(self._dist_matrix[i][j])

    def _all_completed(self) -> bool:
        """所有任务是否完成。"""
        return all(t.completed for t in self.tasks)

    def _estimate_optimal_distance(self) -> float:
        """
        估算当前任务的最优距离 (空间感知启发式的近似)。
        
        用于计算效率奖励: optimal_dist / actual_dist → 越接近1越好。
        """
        if not self.tasks:
            return 0.0
        
        pending = [t for t in self.tasks if not t.completed]
        completed = [t for t in self.tasks if t.completed]
        
        if not pending:
            # 所有任务完成, 估算已完成任务的最优距离
            left_tables = [t for t in self.tasks if f'table{t.target_table}' in self.SPATIAL_CLUSTERS['left']]
            right_tables = [t for t in self.tasks if f'table{t.target_table}' in self.SPATIAL_CLUSTERS['right']]
            
            optimal = 0.0
            loc = 'home'
            
            for side_tasks in [left_tables, right_tables]:
                if not side_tasks:
                    continue
                optimal += self._get_distance(loc, 'bar')
                loc = 'bar'
                for t in sorted(side_tasks, key=lambda t: self._get_distance(loc, t.target_name)):
                    optimal += self._get_distance(loc, t.target_name)
                    loc = t.target_name
            
            optimal += self._get_distance(loc, 'home')
            return optimal
        
        return 0.0

    def _same_side(self, loc_a: str, loc_b: str) -> bool:
        """判断两个位置是否在同一空间聚类 (同侧)。"""
        for cluster in self.SPATIAL_CLUSTERS.values():
            if loc_a in cluster and loc_b in cluster:
                return True
        return False

    def _generate_tasks(self, num: int) -> List[DeliveryTask]:
        """随机生成配送任务 (30%概率带deadline, 训练时间感知能力)。"""
        tasks = []
        for idx in range(num):
            cup_type = random.choice(['hot', 'ice'])
            table = random.randint(1, 6)
            deadline = 0.0
            if random.random() < 0.5:
                deadline = float(random.randint(25, 100))
            tasks.append(DeliveryTask(
                task_id=idx, cup_type=cup_type, target_table=table,
                deadline=deadline,
            ))
        return tasks

    def get_action_mask(self) -> np.ndarray:
        """获取合法动作掩码。

        规则:
            - 全部完成: 只能回 home
            - 持有杯子: 只能去目标桌 (或吧台如果还能取更多杯)
            - 空手有任务: 只能去吧台

        这确保即使 RL 模型训练不充分, 也不会导航到无关的桌子。
        """
        mask = np.zeros(self.action_dim, dtype=bool)

        # 全部完成 -> 只能回 home
        if self._all_completed():
            mask[0] = True
            return mask

        if len(self.carried_cups) > 0:
            # 持有杯子: 允许去目标桌
            for _tid, _ctype, ttable in self.carried_cups:
                target_idx = self.LOCATION_NAMES.index(f'table{ttable}')
                mask[target_idx] = True

            # 如果还能装更多杯, 且还有未取的任务, 允许去吧台
            if len(self.carried_cups) < self.MAX_CARRIED:
                pending_unfetched = [
                    t for t in self.tasks
                    if not t.completed
                    and not any(c[0] == t.task_id for c in self.carried_cups)
                ]
                if pending_unfetched:
                    mask[1] = True  # bar
        else:
            # 空手: 只允许去吧台 (如果有未完成任务)
            pending = [t for t in self.tasks if not t.completed]
            if pending:
                mask[1] = True  # bar
            else:
                mask[0] = True  # home

        return mask

    def get_pending_tasks(self) -> List[DeliveryTask]:
        """获取未完成的任务。"""
        return [t for t in self.tasks if not t.completed]


# ------------------------------------------------------------------ #
#  DQN 网络
# ------------------------------------------------------------------ #

if HAS_TORCH:

    class QNetwork(nn.Module):
        """Q 值网络。"""

        def __init__(self, state_dim: int, action_dim: int,
                     hidden_dim: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim),
            )

        def forward(self, x):
            return self.net(x)

    class ReplayBuffer:
        """经验回放缓冲区。"""

        def __init__(self, capacity: int = 10000):
            self.buffer = deque(maxlen=capacity)

        def push(self, state, action, reward, next_state, done):
            self.buffer.append((state, action, reward, next_state, done))

        def sample(self, batch_size: int):
            batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
            states, actions, rewards, next_states, dones = zip(*batch)
            return (np.array(states, dtype=np.float32),
                    np.array(actions, dtype=np.int64),
                    np.array(rewards, dtype=np.float32),
                    np.array(next_states, dtype=np.float32),
                    np.array(dones, dtype=np.float32))

        def __len__(self):
            return len(self.buffer)


# ------------------------------------------------------------------ #
#  DQN 智能体
# ------------------------------------------------------------------ #

class DQNAgent:
    """
    Double DQN 智能体。

    核心改进:
        - Double DQN: 用 q_net 选动作, target_net 评估 Q 值, 减少过估计
        - 梯度裁剪: 防止梯度爆炸
        - Huber Loss: 对异常值更鲁棒
        - 软更新: 目标网络渐进更新, 训练更稳定
    """

    def __init__(self, state_dim: int = 64, action_dim: int = 8,
                 hidden_dim: int = 256, lr: float = 5e-4,
                 gamma: float = 0.95, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01, epsilon_decay: int = 3000,
                 buffer_capacity: int = 50000, batch_size: int = 128,
                 target_update_freq: int = 200,
                 use_soft_update: bool = True,
                 soft_update_tau: float = 0.005):
        if not HAS_TORCH:
            raise RuntimeError('PyTorch 未安装，无法使用 DQNAgent')

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.use_soft_update = use_soft_update
        self.soft_update_tau = soft_update_tau

        # Q 网络 + 目标网络
        self.q_net = QNetwork(state_dim, action_dim, hidden_dim)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity)

        # Epsilon 贪心参数
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self._train_steps = 0

        # 训练统计
        self.train_rewards = []
        self.train_losses = []

    def select_action(self, state: np.ndarray,
                      action_mask: np.ndarray = None,
                      training: bool = False) -> int:
        """选择动作。"""
        if training and random.random() < self.epsilon:
            if action_mask is not None:
                valid_actions = np.where(action_mask)[0]
                if len(valid_actions) > 0:
                    return int(random.choice(valid_actions))
            return random.randrange(self.action_dim)

        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_t).squeeze(0).numpy()

        if action_mask is not None:
            q_values[~action_mask] = -1e9

        return int(np.argmax(q_values))

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """获取所有动作的 Q 值 (用于调试/诊断)。"""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_t).squeeze(0).numpy()
        return q_values

    def store_transition(self, state, action, reward, next_state, done):
        """存储转移。"""
        self.buffer.push(state, action, reward, next_state, done)

    def update(self) -> Optional[float]:
        """执行一次 Double DQN 参数更新。"""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size)

        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions).unsqueeze(1)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones).unsqueeze(1)

        q_values = self.q_net(states_t).gather(1, actions_t)

        # ── Double DQN: q_net 选动作, target_net 评估 Q 值 ──
        with torch.no_grad():
            # 用 q_net 选择最优动作
            next_actions = self.q_net(next_states_t).argmax(1, keepdim=True)
            # 用 target_net 评估选中动作的 Q 值
            next_q = self.target_net(next_states_t).gather(1, next_actions)
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        # Huber Loss (对异常值更鲁棒)
        loss = nn.SmoothL1Loss()(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._train_steps += 1

        # 目标网络更新
        if self.use_soft_update:
            # 软更新: 每步渐进更新
            self._soft_update_target()
        else:
            # 硬更新: 每 target_update_freq 步完全复制
            if self._train_steps % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())

        self.epsilon = self.epsilon_end + (
            self.epsilon_start - self.epsilon_end
        ) * math.exp(-1.0 * self._train_steps / self.epsilon_decay)

        loss_val = loss.item()
        self.train_losses.append(loss_val)
        return loss_val

    def _soft_update_target(self):
        """软更新目标网络: θ_target = τ * θ_q + (1-τ) * θ_target"""
        for target_param, q_param in zip(
                self.target_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(
                self.soft_update_tau * q_param.data +
                (1.0 - self.soft_update_tau) * target_param.data)

    def save_model(self, path: str):
        """保存模型。"""
        torch.save({
            'q_net': self.q_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'train_steps': self._train_steps,
            'epsilon': self.epsilon,
        }, path)
        print(f'[DQN] 模型已保存到 {path}')

    def load_model(self, path: str):
        """加载模型。"""
        if not os.path.exists(path):
            print(f'[DQN] 模型文件不存在: {path}')
            return False
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self._train_steps = checkpoint.get('train_steps', 0)
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
        print(f'[DQN] 模型已加载 from {path} (steps={self._train_steps}, eps={self.epsilon:.3f})')
        return True


# ------------------------------------------------------------------ #
#  训练场景定义 (与 experiment.py 保持一致)
# ------------------------------------------------------------------ #

TRAINING_SCENARIOS = [
    # 同侧2桌 (高空间相关性)
    [DeliveryTask(task_id=0, cup_type='ice', target_table=2),
     DeliveryTask(task_id=1, cup_type='hot', target_table=3)],
    # 异侧2桌 (低空间相关性)
    [DeliveryTask(task_id=0, cup_type='hot', target_table=1),
     DeliveryTask(task_id=1, cup_type='ice', target_table=6)],
    # 混合3桌 (中等空间相关性)
    [DeliveryTask(task_id=0, cup_type='ice', target_table=2),
     DeliveryTask(task_id=1, cup_type='hot', target_table=3),
     DeliveryTask(task_id=2, cup_type='ice', target_table=5)],
    # 同侧3桌 (高空间相关性+多任务)
    [DeliveryTask(task_id=0, cup_type='hot', target_table=1),
     DeliveryTask(task_id=1, cup_type='ice', target_table=2),
     DeliveryTask(task_id=2, cup_type='hot', target_table=3)],
    # 异侧3桌
    [DeliveryTask(task_id=0, cup_type='hot', target_table=4),
     DeliveryTask(task_id=1, cup_type='ice', target_table=5),
     DeliveryTask(task_id=2, cup_type='hot', target_table=6)],
    # 同侧2桌 (右侧)
    [DeliveryTask(task_id=0, cup_type='ice', target_table=4),
     DeliveryTask(task_id=1, cup_type='hot', target_table=5)],
    # 2桌混合
    [DeliveryTask(task_id=0, cup_type='hot', target_table=2),
     DeliveryTask(task_id=1, cup_type='ice', target_table=5)],
    # 3桌混合
    [DeliveryTask(task_id=0, cup_type='ice', target_table=1),
     DeliveryTask(task_id=1, cup_type='hot', target_table=4),
     DeliveryTask(task_id=2, cup_type='ice', target_table=6)],
    # ── 带 deadline 的时间感知训练场景 (deadline单位: 秒, 精确计算确保冲突) ──
    # 同侧2桌 冲突: table3紧迫(44s→47.2s超时/43s满足) + table2宽松
    [DeliveryTask(task_id=0, cup_type='ice', target_table=3, deadline=44),
     DeliveryTask(task_id=1, cup_type='hot', target_table=2, deadline=90)],
    # 异侧2桌 冲突: table5紧迫(45s→47s超时/43s满足) + table2宽松 (核心冲突场景)
    [DeliveryTask(task_id=0, cup_type='ice', target_table=5, deadline=45),
     DeliveryTask(task_id=1, cup_type='hot', target_table=2, deadline=90)],
    # 同侧2桌: 远桌紧迫+近桌较紧
    [DeliveryTask(task_id=0, cup_type='ice', target_table=3, deadline=46),
     DeliveryTask(task_id=1, cup_type='hot', target_table=2, deadline=55)],
    # 异侧2桌: 远桌紧迫+近桌较紧
    [DeliveryTask(task_id=0, cup_type='ice', target_table=1, deadline=48),
     DeliveryTask(task_id=1, cup_type='hot', target_table=6, deadline=55)],
    # 混合3桌: table3紧迫 + 其他宽松
    [DeliveryTask(task_id=0, cup_type='ice', target_table=2, deadline=80),
     DeliveryTask(task_id=1, cup_type='hot', target_table=3, deadline=46),
     DeliveryTask(task_id=2, cup_type='ice', target_table=5, deadline=90)],
    # 同侧2桌: 宽松deadline (无冲突, 空间最优即可)
    [DeliveryTask(task_id=0, cup_type='ice', target_table=2, deadline=90),
     DeliveryTask(task_id=1, cup_type='hot', target_table=3, deadline=90)],
    # 异侧2桌: 两个都紧迫
    [DeliveryTask(task_id=0, cup_type='hot', target_table=1, deadline=40),
     DeliveryTask(task_id=1, cup_type='ice', target_table=6, deadline=40)],
    # 同侧2桌: 两个都很紧迫
    [DeliveryTask(task_id=0, cup_type='ice', target_table=2, deadline=35),
     DeliveryTask(task_id=1, cup_type='hot', target_table=3, deadline=35)],
    # 异侧2桌: 与场景7反向 (table2紧迫+table5宽松)
    [DeliveryTask(task_id=0, cup_type='ice', target_table=2, deadline=44),
     DeliveryTask(task_id=1, cup_type='hot', target_table=5, deadline=90)],
    # 3桌混合: 各种紧迫度
    [DeliveryTask(task_id=0, cup_type='hot', target_table=1, deadline=70),
     DeliveryTask(task_id=1, cup_type='ice', target_table=4, deadline=40),
     DeliveryTask(task_id=2, cup_type='hot', target_table=6, deadline=70)],
]


# ------------------------------------------------------------------ #
#  训练函数
# ------------------------------------------------------------------ #

def train(env: CafeRLEnv, agent: DQNAgent,
          episodes: int = 5000,
          max_tasks_per_episode: int = 5,
          save_path: str = 'cafe_dqn_model.pth',
          save_every: int = 200,
          log_every: int = 50,
          eval_every: int = 200):
    """
    训练 Double DQN 智能体 (课程学习 + 场景化训练 + 定期评估)。

    训练策略:
        1. 课程学习: 逐步增加任务数
        2. 场景化训练: 50%概率使用预定义场景, 50%随机生成
        3. 定期评估: 用贪心策略跑多轮, 保存最佳模型
        4. 最佳模型选择: 同时考虑奖励和距离效率
    """
    print(f'\n[DQN] 开始训练: episodes={episodes}, max_tasks={max_tasks_per_episode}')
    print(f'  状态维度: {env.state_dim}, 动作维度: {env.action_dim}')
    print(f'  多杯携带: MAX_CARRIED={env.MAX_CARRIED}')
    print(f'  Double DQN: q_net选动作 + target_net评估Q值')
    print(f'  场景化训练: {len(TRAINING_SCENARIOS)}个预定义场景 + 随机生成')
    print(f'  保存路径: {save_path}')
    print('=' * 60)

    best_avg_reward = -float('inf')
    best_avg_dist = float('inf')
    phase1_end = int(episodes * 0.2)
    phase2_end = int(episodes * 0.5)

    for ep in range(1, episodes + 1):
        # 场景化训练: 70%概率使用预定义场景 (其中含deadline冲突)
        use_scenario = random.random() < 0.7 or ep <= phase1_end

        if use_scenario:
            scenario = random.choice(TRAINING_SCENARIOS)
            tasks = [DeliveryTask(
                task_id=t.task_id, cup_type=t.cup_type,
                target_table=t.target_table, deadline=t.deadline,
            ) for t in scenario]
            state = env.reset(tasks=tasks)
        else:
            # 课程学习: 逐步增加任务数
            if ep <= phase1_end:
                num_tasks = random.randint(1, 2)
            elif ep <= phase2_end:
                num_tasks = random.randint(2, 3)
            else:
                num_tasks = random.randint(2, max_tasks_per_episode)
            state = env.reset(num_tasks=num_tasks)

        total_reward = 0.0
        done = False

        while not done:
            action_mask = env.get_action_mask()
            action = agent.select_action(state, action_mask, training=True)
            next_state, reward, done, info = env.step(action)
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.update()
            state = next_state
            total_reward += reward

        agent.train_rewards.append(total_reward)

        if ep % log_every == 0:
            recent = agent.train_rewards[-log_every:]
            avg_reward = np.mean(recent)
            avg_loss = np.mean(agent.train_losses[-100:]) if agent.train_losses else 0
            print(f'  Episode {ep:>4d}/{episodes} | '
                  f'平均奖励: {avg_reward:>7.2f} | '
                  f'epsilon: {agent.epsilon:.3f} | '
                  f'loss: {avg_loss:.4f} | '
                  f'完成: {info.get("completed", 0)}/{info.get("total_tasks", 0)} | '
                  f'距离: {info.get("total_distance", 0):.1f}m')

        # 定期评估: 用贪心策略跑多轮, 保存最佳模型
        if ep % eval_every == 0:
            eval_rewards = []
            eval_distances = []
            eval_completions = []
            old_eps = agent.epsilon
            agent.epsilon = 0.0

            # 评估1: 随机场景
            for _ in range(5):
                s = env.reset(num_tasks=random.randint(2, 3))
                d = False
                r_total = 0.0
                while not d:
                    a = agent.select_action(s, env.get_action_mask(), training=False)
                    s, r, d, i = env.step(a)
                    r_total += r
                eval_rewards.append(r_total)
                eval_distances.append(i.get('total_distance', 0))
                eval_completions.append(i.get('completed', 0))

            # 评估2: 预定义场景 (保留deadline)
            for scenario in TRAINING_SCENARIOS[:4]:
                tasks = [DeliveryTask(
                    task_id=t.task_id, cup_type=t.cup_type,
                    target_table=t.target_table, deadline=t.deadline,
                ) for t in scenario]
                s = env.reset(tasks=tasks)
                d = False
                r_total = 0.0
                while not d:
                    a = agent.select_action(s, env.get_action_mask(), training=False)
                    s, r, d, i = env.step(a)
                    r_total += r
                eval_rewards.append(r_total)
                eval_distances.append(i.get('total_distance', 0))
                eval_completions.append(i.get('completed', 0))

            agent.epsilon = old_eps
            avg_eval = np.mean(eval_rewards)
            avg_dist = np.mean(eval_distances)
            avg_completion = np.mean(eval_completions)
            print(f'  [评估] Episode {ep} | '
                  f'平均奖励: {avg_eval:.2f} | '
                  f'平均距离: {avg_dist:.1f}m | '
                  f'平均完成: {avg_completion:.1f}')

            # 综合评估: 奖励高 + 距离短 + 完成率高
            is_better = False
            if avg_completion > 0 and avg_eval > best_avg_reward:
                is_better = True
            elif avg_eval > best_avg_reward * 0.95 and avg_dist < best_avg_dist:
                is_better = True

            if is_better:
                best_avg_reward = max(best_avg_reward, avg_eval)
                best_avg_dist = avg_dist
                agent.save_model(save_path.replace('.pth', '_best.pth'))
                print(f'  [评估] ★ 新最佳模型! 奖励={avg_eval:.2f}, 距离={avg_dist:.1f}m')

        if ep % save_every == 0:
            agent.save_model(save_path.replace('.pth', f'_ep{ep}.pth'))

    # 保存训练历史 (rewards + losses)
    history_path = save_path.replace('.pth', '_training_history.json')
    history = {
        'episodes': len(agent.train_rewards),
        'rewards': [float(r) for r in agent.train_rewards],
        'losses': [float(l) for l in agent.train_losses],
        'best_avg_reward': float(best_avg_reward),
        'best_avg_dist': float(best_avg_dist),
    }
    import json
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f'[DQN] 训练历史已保存到: {history_path}')

    # 最终保存 + 加载最佳模型
    agent.save_model(save_path)
    best_path = save_path.replace('.pth', '_best.pth')
    if os.path.exists(best_path):
        agent.load_model(best_path)
        agent.save_model(save_path)
        print(f'[DQN] 已用最佳模型覆盖最终模型')
    print(f'[DQN] 训练完成! 最佳平均奖励: {best_avg_reward:.2f}')


# ------------------------------------------------------------------ #
#  主入口
# ------------------------------------------------------------------ #

def main():
    """训练入口。"""
    import argparse
    parser = argparse.ArgumentParser(description='Cafe RL Agent Training')
    parser.add_argument('--mode', default='train', choices=['train', 'eval'])
    parser.add_argument('--episodes', type=int, default=10000)
    parser.add_argument('--max-tasks', type=int, default=5)
    parser.add_argument('--model-path', default='cafe_dqn_model.pth')
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--hidden-dim', type=int, default=256)
    args = parser.parse_args()

    if not HAS_TORCH:
        print('错误: 需要安装 PyTorch')
        return

    env = CafeRLEnv(max_steps=60)
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )

    if args.mode == 'train':
        train(env, agent,
              episodes=args.episodes,
              max_tasks_per_episode=args.max_tasks,
              save_path=args.model_path)
    elif args.mode == 'eval':
        agent.load_model(args.model_path)
        agent.epsilon = 0.0
        state = env.reset(num_tasks=2)
        done = False
        total_reward = 0.0
        print('\n[评估] 开始...')
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            print(f'  动作: {info["action_name"]} | '
                  f'奖励: {reward:.2f} | 携带: {info.get("carried", 0)} | '
                  f'事件: {info["events"]}')
            state = next_state
        print(f'\n[评估] 总奖励: {total_reward:.2f}, '
              f'完成: {env.completed_count}/{len(env.tasks)}, '
              f'总距离: {env.total_distance:.1f}m')


if __name__ == '__main__':
    main()
