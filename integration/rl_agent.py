"""Capacity-aware spatio-temporal Double DQN for cafe delivery.

The environment exposes explicit pickup decisions.  A policy therefore
chooses both which orders to batch at the bar and the order in which carried
cups are delivered.  The fixed 64-dimensional state contains per-table order,
cup-type, deadline, and relative-position features.  Action masks enforce the
two-arm carrying capacity and are also applied to the Double DQN target.
"""

import json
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


def set_global_seed(seed: int, deterministic: bool = True):
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)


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
    PICKUP_ACTION_NAMES = [f'pick_table{i}' for i in range(1, 7)]
    ACTION_NAMES = LOCATION_NAMES + PICKUP_ACTION_NAMES
    NUM_LOCATIONS = 8
    NUM_ACTIONS = len(ACTION_NAMES)
    MAX_CARRIED = 2  # 最多携带2杯 (双臂)
    MAX_TASKS = 6
    DEADLINE_SCALE = 120.0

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
        self.task_completion_times: Dict[int, float] = {}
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

        # 64维状态, 14个容量约束宏动作
        self.state_dim = 64
        self.action_dim = self.NUM_ACTIONS

    def reset(self, tasks: List[DeliveryTask] = None,
              num_tasks: int = 1) -> np.ndarray:
        """重置环境。"""
        self.current_loc = 'home'
        self.carried_cups = []
        self.step_count = 0
        self.total_distance = 0.0
        self.elapsed_time = 0.0
        self.completed_count = 0
        self.task_completion_times = {}
        self._last_delivery_loc = None
        self.trip_count = 0
        self._in_trip = False

        if tasks:
            if len(tasks) > self.MAX_TASKS:
                raise ValueError(f'最多支持 {self.MAX_TASKS} 个并发配送任务')
            self.tasks = [DeliveryTask(
                task_id=t.task_id, cup_type=t.cup_type,
                target_table=t.target_table, completed=False,
                deadline=t.deadline,
            ) for t in tasks]
        else:
            self.tasks = self._generate_tasks(num_tasks)

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """Execute one capacity-aware navigation or pickup macro-action."""
        self.step_count += 1
        action_name = (self.ACTION_NAMES[action]
                       if 0 <= action < self.action_dim else 'invalid')
        reward = -0.05
        info = {'action_name': action_name, 'events': [],
                'carried': len(self.carried_cups)}
        current_mask = self.get_action_mask()
        if (action < 0 or action >= self.action_dim
                or not current_mask[action]):
            reward -= 5.0
            info['events'].append('invalid_action')
        elif action < self.NUM_LOCATIONS:
            target_loc = self.LOCATION_NAMES[action]
            dist = self._get_distance(self.current_loc, target_loc)
            reward -= 0.2 * dist
            self.total_distance += dist
            self.elapsed_time += dist / max(self.NAV_SPEED, 0.01)
            self.current_loc = target_loc
            info['events'].append(f'navigate_{target_loc}')

            if target_loc.startswith('table'):
                table_num = int(target_loc.replace('table', ''))
                carried_idx = next(
                    (i for i, cup in enumerate(self.carried_cups)
                     if cup[2] == table_num), None)
                if carried_idx is not None:
                    task_id, _cup_type, _table = self.carried_cups.pop(carried_idx)
                    task = next(t for t in self.tasks if t.task_id == task_id)
                    task.completed = True
                    self.completed_count += 1
                    self.elapsed_time += self.PLACE_TIME
                    self.task_completion_times[task_id] = self.elapsed_time
                    reward += 10.0
                    info['events'].append(f'deliver_table{table_num}')

                    if task.deadline > 0:
                        if self.elapsed_time <= task.deadline:
                            reward += 8.0
                            info['events'].append('deadline_satisfied')
                        else:
                            reward -= 8.0
                            info['events'].append('deadline_missed')

                    if (self._last_delivery_loc
                            and self._same_side(self._last_delivery_loc,
                                                target_loc)):
                        reward += 1.0
                        info['events'].append('same_side_delivery')
                    self._last_delivery_loc = target_loc
                    if not self.carried_cups:
                        self._in_trip = False

            elif target_loc == 'home' and self._all_completed():
                reward += 5.0
                info['events'].append('mission_complete')
        else:
            table_num = action - self.NUM_LOCATIONS + 1
            candidates = [
                t for t in self._unfetched_tasks()
                if t.target_table == table_num
            ]
            if candidates:
                task = min(
                    candidates,
                    key=lambda t: (t.deadline <= 0,
                                   t.deadline if t.deadline > 0 else float('inf'),
                                   t.task_id),
                )
                self.carried_cups.append(
                    (task.task_id, task.cup_type, task.target_table))
                self.elapsed_time += self.GRAB_TIME
                reward += 0.5
                info['events'].append(
                    f'grab_{task.cup_type}_table{task.target_table}')
                if not self._in_trip:
                    self.trip_count += 1
                    self._in_trip = True
                if len(self.carried_cups) == self.MAX_CARRIED:
                    reward += 1.0
                    info['events'].append('full_load_batching')

        mission_complete = self._all_completed() and not self.carried_cups
        done = ((mission_complete and self.current_loc == 'home')
                or self.step_count >= self.max_steps)
        if self.step_count >= self.max_steps and not mission_complete:
            reward -= 10.0
            info['events'].append('step_limit')

        info['total_distance'] = self.total_distance
        info['completed'] = self.completed_count
        info['total_tasks'] = len(self.tasks)
        info['carried_count'] = len(self.carried_cups)
        info['trip_count'] = self.trip_count
        info['elapsed_time'] = self.elapsed_time
        info['task_completion_times'] = dict(self.task_completion_times)

        return self._get_state(), reward, done, info

    def _get_state(self) -> np.ndarray:
        """Return the documented 64-dimensional spatio-temporal state."""
        n = self.NUM_LOCATIONS
        loc_onehot = np.zeros(n, dtype=np.float32)
        loc_idx = self.LOCATION_NAMES.index(self.current_loc)
        loc_onehot[loc_idx] = 1.0

        pending_counts = np.zeros(6, dtype=np.float32)
        carried_flags = np.zeros(6, dtype=np.float32)
        cup_types = np.zeros(12, dtype=np.float32)
        deadline_slack = np.zeros(6, dtype=np.float32)
        carried_ids = {cup[0] for cup in self.carried_cups}

        for table_num in range(1, 7):
            active = [
                t for t in self.tasks
                if not t.completed and t.target_table == table_num
            ]
            pending_counts[table_num - 1] = min(
                sum(t.task_id not in carried_ids for t in active) / 2.0, 1.0)
            carried_flags[table_num - 1] = float(any(
                t.task_id in carried_ids for t in active))
            if active:
                representative = min(
                    active,
                    key=lambda t: (t.deadline <= 0,
                                   t.deadline if t.deadline > 0 else float('inf'),
                                   t.task_id),
                )
                type_offset = 0 if representative.cup_type == 'hot' else 1
                cup_types[(table_num - 1) * 2 + type_offset] = 1.0
                if representative.deadline > 0:
                    deadline_slack[table_num - 1] = np.clip(
                        (representative.deadline - self.elapsed_time)
                        / self.DEADLINE_SCALE, -1.0, 1.0)
                else:
                    deadline_slack[table_num - 1] = 1.0

        max_dist = float(np.max(self._dist_matrix)) + 1e-8
        dist_features = self._dist_matrix[loc_idx] / max_dist
        current_x, current_y = self.LOCATION_COORDS[self.current_loc]
        relative_table_xy = []
        for table_num in range(1, 7):
            table_x, table_y = self.LOCATION_COORDS[f'table{table_num}']
            relative_table_xy.extend([
                (table_x - current_x) / max_dist,
                (table_y - current_y) / max_dist,
            ])

        load_onehot = np.zeros(self.MAX_CARRIED + 1, dtype=np.float32)
        load_onehot[min(len(self.carried_cups), self.MAX_CARRIED)] = 1.0
        meta_features = np.array([
            self.step_count / self.max_steps,
            sum(not t.completed for t in self.tasks) / max(len(self.tasks), 1),
            len(self.carried_cups) / self.MAX_CARRIED,
        ], dtype=np.float32)

        state = np.concatenate([
            loc_onehot, pending_counts, carried_flags, cup_types,
            deadline_slack, dist_features,
            np.asarray(relative_table_xy, dtype=np.float32),
            load_onehot, meta_features,
        ]).astype(np.float32)
        if state.shape != (self.state_dim,):
            raise RuntimeError(f'状态维度错误: {state.shape}, 预期(64,)')
        return state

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

    def _unfetched_tasks(self) -> List[DeliveryTask]:
        """Return unfinished tasks that are not currently carried."""
        carried_ids = {cup[0] for cup in self.carried_cups}
        return [
            task for task in self.tasks
            if not task.completed and task.task_id not in carried_ids
        ]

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
        """Generate unique-table tasks for reproducible benchmark episodes."""
        num = max(1, min(num, self.MAX_TASKS))
        tasks = []
        tables = random.sample(range(1, 7), num)
        for idx, table in enumerate(tables):
            cup_type = random.choice(['hot', 'ice'])
            deadline = 0.0
            if random.random() < 0.5:
                deadline = float(random.randint(35, 120))
            tasks.append(DeliveryTask(
                task_id=idx, cup_type=cup_type, target_table=table,
                deadline=deadline,
            ))
        return tasks

    def get_action_mask(self) -> np.ndarray:
        """Return legal navigation and explicit pickup macro-actions."""
        mask = np.zeros(self.action_dim, dtype=bool)

        if self._all_completed() and not self.carried_cups:
            mask[0] = True
            return mask

        if self.current_loc == 'bar':
            if len(self.carried_cups) < self.MAX_CARRIED:
                for task in self._unfetched_tasks():
                    mask[self.NUM_LOCATIONS + task.target_table - 1] = True
            for _tid, _ctype, ttable in self.carried_cups:
                mask[self.LOCATION_NAMES.index(f'table{ttable}')] = True
        else:
            if self.carried_cups:
                for _tid, _ctype, ttable in self.carried_cups:
                    mask[self.LOCATION_NAMES.index(f'table{ttable}')] = True
            elif self._unfetched_tasks():
                mask[1] = True
            else:
                mask[0] = True

        if not mask.any():
            raise RuntimeError('当前状态没有合法动作')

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

        def push(self, state, action, reward, next_state, done,
                 next_action_mask):
            self.buffer.append((state, action, reward, next_state, done,
                                next_action_mask))

        def sample(self, batch_size: int):
            batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
            (states, actions, rewards, next_states, dones,
             next_action_masks) = zip(*batch)
            return (np.array(states, dtype=np.float32),
                    np.array(actions, dtype=np.int64),
                    np.array(rewards, dtype=np.float32),
                    np.array(next_states, dtype=np.float32),
                    np.array(dones, dtype=np.float32),
                    np.array(next_action_masks, dtype=bool))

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

    def __init__(self, state_dim: int = 64, action_dim: int = 14,
                 hidden_dim: int = 256, lr: float = 1e-4,
                 gamma: float = 0.99, epsilon_start: float = 1.0,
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

    def store_transition(self, state, action, reward, next_state, done,
                         next_action_mask):
        """存储转移。"""
        self.buffer.push(state, action, reward, next_state, done,
                         next_action_mask)

    def update(self) -> Optional[float]:
        """执行一次 Double DQN 参数更新。"""
        if len(self.buffer) < self.batch_size:
            return None

        (states, actions, rewards, next_states, dones,
         next_action_masks) = self.buffer.sample(self.batch_size)

        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions).unsqueeze(1)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones).unsqueeze(1)
        next_action_masks_t = torch.BoolTensor(next_action_masks)

        q_values = self.q_net(states_t).gather(1, actions_t)

        # ── Double DQN: q_net 选动作, target_net 评估 Q 值 ──
        with torch.no_grad():
            online_next_q = self.q_net(next_states_t)
            online_next_q = online_next_q.masked_fill(
                ~next_action_masks_t, -torch.inf)
            next_actions = online_next_q.argmax(1, keepdim=True)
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
        try:
            self.q_net.load_state_dict(checkpoint['q_net'])
            self.target_net.load_state_dict(checkpoint['target_net'])
        except RuntimeError as exc:
            print(f'[DQN] 模型结构与当前环境不兼容: {exc}')
            return False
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


def build_validation_scenarios(seed: int = 99173,
                               count: int = 24):
    """Build a fixed validation split without advancing global RNG state."""
    rng = random.Random(seed)
    probe_env = CafeRLEnv()
    scenarios = []
    for _ in range(count):
        task_count = rng.randint(2, 5)
        tables = rng.sample(range(1, 7), task_count)
        scenario = []
        for task_id, table_num in enumerate(tables):
            deadline = 0.0
            if rng.random() < 0.7:
                direct_time = (
                    probe_env._get_distance('home', 'bar')
                    / probe_env.NAV_SPEED + probe_env.GRAB_TIME
                    + probe_env._get_distance('bar', f'table{table_num}')
                    / probe_env.NAV_SPEED + probe_env.PLACE_TIME)
                deadline = direct_time * rng.uniform(1.0, 2.2)
            scenario.append(DeliveryTask(
                task_id=task_id,
                cup_type=rng.choice(['hot', 'ice']),
                target_table=table_num,
                deadline=deadline,
            ))
        scenarios.append(scenario)
    return scenarios


EVALUATION_SCENARIOS = build_validation_scenarios()


def clone_tasks(tasks: List[DeliveryTask]) -> List[DeliveryTask]:
    return [DeliveryTask(
        task_id=t.task_id,
        cup_type=t.cup_type,
        target_table=t.target_table,
        deadline=t.deadline,
    ) for t in tasks]


def evaluate_agent(env: CafeRLEnv, agent: DQNAgent,
                   scenarios: List[List[DeliveryTask]]) -> dict:
    """Evaluate greedily on fixed scenarios without mutating training data."""
    rewards, distances, completion_rates, deadline_rates = [], [], [], []
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0
    for scenario in scenarios:
        state = env.reset(tasks=clone_tasks(scenario))
        done = False
        total_reward = 0.0
        while not done:
            mask = env.get_action_mask()
            action = agent.select_action(state, mask, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
        distances.append(info['total_distance'])
        completion_rates.append(info['completed'] / max(info['total_tasks'], 1))
        deadline_tasks = [t for t in env.tasks if t.deadline > 0]
        if deadline_tasks:
            met = sum(
                env.task_completion_times.get(t.task_id, float('inf')) <= t.deadline
                for t in deadline_tasks
            )
            deadline_rates.append(met / len(deadline_tasks))
    agent.epsilon = old_epsilon
    return {
        'mean_reward': float(np.mean(rewards)),
        'mean_distance': float(np.mean(distances)),
        'completion_rate': float(np.mean(completion_rates)),
        'deadline_satisfaction': (
            float(np.mean(deadline_rates)) if deadline_rates else None),
    }


# ------------------------------------------------------------------ #
#  训练函数
# ------------------------------------------------------------------ #

def train(env: CafeRLEnv, agent: DQNAgent,
          episodes: int = 5000,
          max_tasks_per_episode: int = 5,
          save_path: str = 'cafe_dqn_model.pth',
          save_every: int = 200,
          log_every: int = 50,
          eval_every: int = 200,
          seed: int = 42):
    """
    训练 Double DQN 智能体 (课程学习 + 场景化训练 + 定期评估)。

    训练策略:
        1. 课程学习: 逐步增加任务数
        2. 场景化训练: 50%概率使用预定义场景, 50%随机生成
        3. 定期评估: 用贪心策略跑多轮, 保存最佳模型
        4. 最佳模型选择: 同时考虑奖励和距离效率
    """
    set_global_seed(seed)
    print(f'\n[DQN] 开始训练: episodes={episodes}, max_tasks={max_tasks_per_episode}, seed={seed}')
    print(f'  状态维度: {env.state_dim}, 动作维度: {env.action_dim}')
    print(f'  多杯携带: MAX_CARRIED={env.MAX_CARRIED}')
    print(f'  Double DQN: q_net选动作 + target_net评估Q值')
    print(f'  场景化训练: {len(TRAINING_SCENARIOS)}个预定义场景 + 随机生成')
    print(f'  保存路径: {save_path}')
    print('=' * 60)

    best_avg_reward = -float('inf')
    best_avg_dist = float('inf')
    best_selection_score = -float('inf')
    evaluation_history = []
    phase1_end = int(episodes * 0.2)
    phase2_end = int(episodes * 0.5)

    for ep in range(1, episodes + 1):
        # Fixed scenarios stabilize early learning; random episodes dominate
        # later training to reduce memorization of table/deadline combinations.
        use_scenario = random.random() < 0.35 or ep <= phase1_end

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
            next_action_mask = env.get_action_mask()
            agent.store_transition(
                state, action, reward, next_state, done, next_action_mask)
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
            metrics = evaluate_agent(env, agent, EVALUATION_SCENARIOS)
            metrics['episode'] = ep
            evaluation_history.append(metrics)
            avg_eval = metrics['mean_reward']
            avg_dist = metrics['mean_distance']
            avg_completion = metrics['completion_rate']
            deadline_score = metrics['deadline_satisfaction'] or 0.0
            selection_score = (avg_eval + 10.0 * deadline_score
                               - 0.05 * avg_dist)
            print(f'  [评估] Episode {ep} | '
                  f'平均奖励: {avg_eval:.2f} | '
                  f'平均距离: {avg_dist:.1f}m | '
                  f'完成率: {avg_completion:.1%} | '
                  f'Deadline: {deadline_score:.1%}')

            # 综合评估: 奖励高 + 距离短 + 完成率高
            is_better = (avg_completion >= 0.999
                         and selection_score > best_selection_score)

            if is_better:
                best_selection_score = selection_score
                best_avg_reward = avg_eval
                best_avg_dist = avg_dist
                agent.save_model(save_path.replace('.pth', '_best.pth'))
                print(f'  [评估] ★ 新最佳模型! score={selection_score:.2f}, '
                      f'奖励={avg_eval:.2f}, 距离={avg_dist:.1f}m')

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
        'best_selection_score': float(best_selection_score),
        'seed': seed,
        'state_dim': env.state_dim,
        'action_dim': env.action_dim,
        'evaluation': evaluation_history,
    }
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
    parser.add_argument('--model-path', default='cafe_dqn_model_revision.pth')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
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
              save_path=args.model_path,
              seed=args.seed)
    elif args.mode == 'eval':
        agent.load_model(args.model_path)
        agent.epsilon = 0.0
        state = env.reset(num_tasks=2)
        done = False
        total_reward = 0.0
        print('\n[评估] 开始...')
        while not done:
            action = agent.select_action(state, env.get_action_mask())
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
