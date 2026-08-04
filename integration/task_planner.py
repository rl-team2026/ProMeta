"""
task_planner.py — 任务规划模块（多杯携带 + 时空感知调度）

核心升级:
    1. 多杯路径规划: 支持同时携带2杯, 减少往返吧台次数
    2. 空间代价矩阵: 基于距离和空间聚类的代价计算
    3. 时序依赖: 任务优先级和截止时间
    4. 三种策略对比: 顺序(基线) / 贪心 / RL
    5. 量化评估: 总距离/总步数/吧台往返次数/空间效率

关键实验设计:
    顺序策略: home → bar → table_i → bar → table_j → bar → ... → home
              每次只送1杯, 必须往返吧台
    RL策略:   home → bar(取2杯) → table_i → table_j → bar(取1杯) → ... → home
              同侧桌连续送, 减少往返

    同侧桌连续送节省分析:
      table2→table3 (同侧): 3.65m
      table2→bar→table3 (绕行): 1.23+4.95 = 6.18m
      节省: (6.18-3.65)/6.18 = 40.9%
"""

import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT_DIR)

from scene_model import SceneModel
from rl_agent import CafeRLEnv, DQNAgent, DeliveryTask, HAS_TORCH
from time_predictor import TimePredictor


# ------------------------------------------------------------------ #
#  执行步骤数据结构
# ------------------------------------------------------------------ #

@dataclass
class ExecutionStep:
    """单个执行步骤。"""
    step_id: int
    action: str            # 'navigate', 'grab', 'place', 'wait'
    target: str            # 目标位置名称
    description: str       # 中文描述
    estimated_cost: float  # 预估代价 (距离或时间)
    metadata: dict = field(default_factory=dict)


@dataclass
class ExecutionPlan:
    """完整执行计划。"""
    steps: List[ExecutionStep]
    total_cost: float
    total_distance: float
    delivery_distance: float
    bar_visits: int
    trip_count: int
    min_trips: int
    task_ids: List[int]
    strategy: str
    deadline_satisfaction: float = 0.0
    task_completion_times: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)


# ------------------------------------------------------------------ #
#  LLM 任务分解 Prompt
# ------------------------------------------------------------------ #

DECOMPOSE_SYSTEM_PROMPT = """\
你是一个咖啡厅服务机器人的任务规划助手。你的任务是从用户的请求中分解出所有子任务。

咖啡厅布局:
- 吧台(bar): 取咖啡的位置
- 6张桌子(table1-table6): 顾客位置
- 待命区(home): 机器人起始/返回位置

空间布局:
- 左侧 (table1, table2, table3): x=1.35 附近
- 右侧 (table4, table5, table6): x=-2.25 附近

可用的咖啡类型: 热咖啡(hot), 冰咖啡(ice)

规则:
- 从用户请求中提取所有配送任务
- 每个任务包含: 桌号(1-6)、咖啡类型(hot/ice)、截止时间/秒(可选)
- 如果用户提到时间限制(如"30秒内"、"尽快"、"马上"), 提取deadline
- 如果没有明确时间限制, deadline填0
- 如果信息不完整，缺失字段填 null，并在 reply 中追问
- 只输出 JSON，不要输出其他内容

输出格式:
{
  "tasks": [
    {"task_id": 0, "table": 桌号, "cup_type": "hot"/"ice", "deadline": 秒数或0},
    {"task_id": 1, "table": 桌号, "cup_type": "hot"/"ice", "deadline": 秒数或0}
  ],
  "reply": "回复文本",
  "all_confirmed": true/false
}

示例:
用户: "3号桌来杯冰咖啡，5号桌要热咖啡"
输出: {"tasks": [{"task_id": 0, "table": 3, "cup_type": "ice", "deadline": 0}, {"task_id": 1, "table": 5, "cup_type": "hot", "deadline": 0}], "reply": "好的，3号桌冰咖啡和5号桌热咖啡，对吗？", "all_confirmed": false}

用户: "2号桌冰咖啡30秒内送到，3号桌热咖啡也尽快"
输出: {"tasks": [{"task_id": 0, "table": 2, "cup_type": "ice", "deadline": 30}, {"task_id": 1, "table": 3, "cup_type": "hot", "deadline": 40}], "reply": "好的，2号桌冰咖啡30秒内送到，3号桌热咖啡也尽快，对吗？", "all_confirmed": false}
"""


# ------------------------------------------------------------------ #
#  TaskPlanner 核心类
# ------------------------------------------------------------------ #

class TaskPlanner:
    """
    任务规划器：LLM分解 + 多杯调度 + 时空感知 + 概率时间预测。

    工作流程:
        1. LLM 从用户输入中分解出子任务列表 (含 deadline)
        2. 概率时间预测: P(完成时间 ≤ deadline) ≥ 1-ε ?
        3. RL 智能体根据场景理解决定最优执行顺序 (多杯携带)
        4. 生成可执行的步骤序列
        5. 在线重规划: 执行中检测超时风险
        6. 对比不同策略的量化指标
    """

    LOCATION_NAMES = CafeRLEnv.LOCATION_NAMES
    ACTION_NAMES = CafeRLEnv.ACTION_NAMES
    SPATIAL_CLUSTERS = CafeRLEnv.SPATIAL_CLUSTERS

    def __init__(self, scene_model: SceneModel = None,
                 rl_agent: DQNAgent = None,
                 time_predictor: TimePredictor = None):
        self.scene_model = scene_model or SceneModel()
        self.rl_agent = rl_agent
        self._env = CafeRLEnv(scene_model=scene_model)
        self.time_predictor = time_predictor or TimePredictor()

    # -------------------------------------------------------------- #
    #  LLM 任务分解
    # -------------------------------------------------------------- #

    def decompose_with_llm(self, user_input: str,
                           llm_chat_func=None) -> Tuple[List[DeliveryTask], str, bool]:
        """使用 LLM 从用户输入中分解任务。"""
        if llm_chat_func:
            messages = [
                {"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT},
                {"role": "user", "content": user_input},
            ]
            response = llm_chat_func(messages)
            return self._parse_decompose_response(response)
        return self._rule_based_decompose(user_input)

    def _parse_decompose_response(self, response: str) -> Tuple[List[DeliveryTask], str, bool]:
        """解析 LLM 分解响应。"""
        text = response.strip()
        if text.startswith('```'):
            text = text.split('\n', 1)[1] if '\n' in text else text[3:]
            if text.endswith('```'):
                text = text[:-3]
            text = text.strip()
        if text.startswith('json'):
            text = text[4:].strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return [], response, False

        tasks = []
        for t in data.get('tasks', []):
            if t.get('table') is not None and t.get('cup_type') is not None:
                tasks.append(DeliveryTask(
                    task_id=t.get('task_id', len(tasks)),
                    cup_type=t['cup_type'],
                    target_table=int(t['table']),
                    deadline=float(t.get('deadline', 0) or 0),
                ))

        reply = data.get('reply', '')
        all_confirmed = data.get('all_confirmed', False)
        return tasks, reply, all_confirmed

    def _rule_based_decompose(self, user_input: str) -> Tuple[List[DeliveryTask], str, bool]:
        """基于规则的任务解析（无 LLM 时的回退方案，支持时间约束）。"""
        import re
        tasks = []
        text = user_input.lower()
        task_id = 0

        # 提取全局 deadline (如 "30秒内", "40s内")
        global_deadline = 0.0
        deadline_match = re.search(r'(\d+)\s*(秒|s|秒钟)\s*(内|里|之前)', text)
        if deadline_match:
            global_deadline = float(deadline_match.group(1))
        elif '尽快' in text or '马上' in text or '赶紧' in text:
            global_deadline = 40.0

        patterns = [
            r'(\d+)\s*号桌\s*.*?(冰|热|hot|ice)',
            r'(冰|热|hot|ice)\s*.*?(\d+)\s*号?桌',
            r'(\d+)\s*桌\s*.*?(冰|热|hot|ice)',
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if pattern == patterns[0]:
                    table_str, cup_str = match
                elif pattern == patterns[1]:
                    cup_str, table_str = match
                else:
                    table_str, cup_str = match

                table_num = int(table_str)
                if table_num < 1 or table_num > 6:
                    continue
                cup_type = 'ice' if cup_str in ('冰', 'ice') else 'hot'
                tasks.append(DeliveryTask(
                    task_id=task_id, cup_type=cup_type,
                    target_table=table_num,
                    deadline=global_deadline,
                ))
                task_id += 1

        if not tasks:
            return [], '抱歉，我没有理解您的需求，请再说一次？', False

        reply_parts = []
        for t in tasks:
            cup_name = '热咖啡' if t.cup_type == 'hot' else '冰咖啡'
            reply_parts.append(f'{t.target_table}号桌{cup_name}')
        reply = f'好的，' + '、'.join(reply_parts) + '，对吗？'
        return tasks, reply, False

    # -------------------------------------------------------------- #
    #  RL 调度 (多杯携带)
    # -------------------------------------------------------------- #

    def schedule_with_rl(self, tasks: List[DeliveryTask],
                         current_loc: str = 'home') -> ExecutionPlan:
        """使用 RL 智能体调度任务执行顺序 (多杯携带)。"""
        if not tasks:
            return ExecutionPlan(steps=[], total_cost=0.0, total_distance=0.0,
                                 delivery_distance=0.0,
                                 bar_visits=0, trip_count=0, min_trips=0,
                                 task_ids=[], strategy='rl')

        state = self._env.reset(tasks=tasks)
        done = False
        action_sequence = []
        total_reward = 0.0

        while not done:
            action_mask = self._env.get_action_mask()
            if self.rl_agent:
                action = self.rl_agent.select_action(
                    state, action_mask, training=False)
                # 调试: 打印 RL 选择的动作和 Q 值
                q_vals = self.rl_agent.get_q_values(state)
                allowed = [self.ACTION_NAMES[i] for i, m in enumerate(action_mask) if m]
                chosen = self.ACTION_NAMES[action]
                print(f'  [RL调度] 当前位置={self._env.current_loc}, '
                      f'携带={len(self._env.carried_cups)}杯, '
                      f'可选={allowed}, 选择={chosen}(idx={action})')
            else:
                action = self._greedy_action(state, action_mask)

            next_state, reward, done, info = self._env.step(action)
            action_sequence.append((action, info))
            total_reward += reward
            state = next_state

        steps = self._actions_to_steps(action_sequence, current_loc)

        # 添加"返回 home"步骤 (与其他策略保持一致, 确保公平对比)
        last_loc = self._env.current_loc
        if last_loc != 'home':
            dist_home = self._env._get_distance(last_loc, 'home')
            if dist_home > 0.01:
                steps.append(ExecutionStep(
                    step_id=len(steps), action='navigate', target='home',
                    description='返回待命位置', estimated_cost=dist_home,
                ))
                self._env.total_distance += dist_home

        total_cost = sum(s.estimated_cost for s in steps)
        total_distance = self._env.total_distance
        delivery_distance = self._compute_delivery_distance(steps)
        bar_visits = self._env.trip_count

        return ExecutionPlan(
            steps=steps,
            total_cost=total_cost,
            total_distance=total_distance,
            delivery_distance=delivery_distance,
            bar_visits=bar_visits,
            trip_count=self._env.trip_count,
            min_trips=self._compute_min_trips(tasks),
            task_ids=[t.task_id for t in tasks],
            strategy='rl' if self.rl_agent else 'greedy',
        )

    def _greedy_action(self, state: np.ndarray,
                       action_mask: np.ndarray) -> int:
        """Capacity-aware nearest/earliest-deadline fallback policy."""
        current_loc = self._env.current_loc
        best_action = 0
        best_score = -float('inf')

        for action in range(self._env.action_dim):
            if not action_mask[action]:
                continue
            if action >= self._env.NUM_LOCATIONS:
                table_num = action - self._env.NUM_LOCATIONS + 1
                candidates = [
                    t for t in self._env._unfetched_tasks()
                    if t.target_table == table_num
                ]
                deadline = min(
                    (t.deadline for t in candidates if t.deadline > 0),
                    default=float('inf'))
                urgency = (20.0 / max(deadline - self._env.elapsed_time, 1.0)
                           if deadline < float('inf') else 0.0)
                batching_bonus = 15.0 if self._env.carried_cups else 0.0
                score = 20.0 + urgency + batching_bonus
            else:
                target = self.LOCATION_NAMES[action]
                dist = self._env._get_distance(current_loc, target)
                priority = 20.0 if target == 'bar' else 0.0
                if target.startswith('table'):
                    table_num = int(target.replace('table', ''))
                    task_ids = {
                        tid for tid, _ctype, ttable in self._env.carried_cups
                        if ttable == table_num
                    }
                    deadlines = [
                        t.deadline for t in self._env.tasks
                        if t.task_id in task_ids and t.deadline > 0
                    ]
                    priority = 30.0
                    if deadlines:
                        priority += 20.0 / max(
                            min(deadlines) - self._env.elapsed_time, 1.0)
                score = priority - dist
            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    # -------------------------------------------------------------- #
    #  顺序调度 (基线, 单杯)
    # -------------------------------------------------------------- #

    def schedule_sequential(self, tasks: List[DeliveryTask],
                            current_loc: str = 'home') -> ExecutionPlan:
        """
        顺序调度 (基线方法): 按任务顺序依次执行, 每次只送1杯。

        流程: home → bar → table_i → bar → table_j → ... → home
        这是传统方法, 不考虑空间优化。
        """
        steps = []
        step_id = 0
        loc = current_loc
        total_cost = 0.0
        total_distance = 0.0
        bar_visits = 0

        for task in tasks:
            cup_name = '热咖啡' if task.cup_type == 'hot' else '冰咖啡'

            # 导航到吧台
            dist = self._env._get_distance(loc, 'bar')
            if dist > 0.01:
                steps.append(ExecutionStep(
                    step_id=step_id, action='navigate', target='bar',
                    description='导航到吧台', estimated_cost=dist,
                ))
                step_id += 1
                total_cost += dist
                total_distance += dist
                loc = 'bar'
                bar_visits += 1

            # 抓取
            steps.append(ExecutionStep(
                step_id=step_id, action='grab', target='bar',
                description=f'抓取{cup_name}', estimated_cost=2.0,
                metadata={'cup_type': task.cup_type},
            ))
            step_id += 1
            total_cost += 2.0

            # 导航到目标桌
            dist = self._env._get_distance(loc, task.target_name)
            if dist > 0.01:
                steps.append(ExecutionStep(
                    step_id=step_id, action='navigate',
                    target=task.target_name,
                    description=f'导航到 {task.target_table} 号桌',
                    estimated_cost=dist,
                ))
                step_id += 1
                total_cost += dist
                total_distance += dist
                loc = task.target_name

            # 放置
            steps.append(ExecutionStep(
                step_id=step_id, action='place',
                target=task.target_name,
                description=f'在 {task.target_table} 号桌放置{cup_name}',
                estimated_cost=2.0,
            ))
            step_id += 1
            total_cost += 2.0

        # 返回 home
        dist = self._env._get_distance(loc, 'home')
        if dist > 0.01:
            steps.append(ExecutionStep(
                step_id=step_id, action='navigate', target='home',
                description='返回待命位置', estimated_cost=dist,
            ))
            total_cost += dist
            total_distance += dist

        return ExecutionPlan(
            steps=steps, total_cost=total_cost,
            total_distance=total_distance,
            delivery_distance=self._compute_delivery_distance(steps),
            bar_visits=bar_visits,
            trip_count=bar_visits,  # 顺序策略: 每次吧台访问就是一次 Trip
            min_trips=self._compute_min_trips(tasks),
            task_ids=[t.task_id for t in tasks],
            strategy='sequential',
        )

    # -------------------------------------------------------------- #
    #  空间感知调度 (启发式, 多杯)
    # -------------------------------------------------------------- #

    def schedule_spatial_aware(self, tasks: List[DeliveryTask],
                               current_loc: str = 'home') -> ExecutionPlan:
        """
        空间感知调度: 多杯携带 + TSP贪心路径。

        策略:
            1. 优先同侧桌分组 (空间相关性高, 顺路配送)
            2. 异侧桌也支持多杯携带 (省去回吧台的往返)
            3. 每组最多 MAX_CARRIED 杯, TSP贪心排序
            4. 关键洞察: 即使异侧, 多杯携带也能节省
               table1→table6 直达3.60m vs table1→bar→table6 绕行8.53m
        """
        if not tasks:
            return ExecutionPlan(steps=[], total_cost=0.0, total_distance=0.0,
                                 delivery_distance=0.0,
                                 bar_visits=0, trip_count=0, min_trips=0,
                                 task_ids=[], strategy='spatial_aware')

        # 按空间聚类分组
        left_tasks = []
        right_tasks = []
        for task in tasks:
            target = task.target_name
            if target in self.SPATIAL_CLUSTERS['left']:
                left_tasks.append(task)
            else:
                right_tasks.append(task)

        # 生成分组: 同侧优先合并, 异侧也尽量多杯携带
        groups = []
        for side_tasks in [left_tasks, right_tasks]:
            if not side_tasks:
                continue
            for i in range(0, len(side_tasks), self._env.MAX_CARRIED):
                groups.append(side_tasks[i:i + self._env.MAX_CARRIED])

        # 如果两组都只有1杯, 且总杯数<=MAX_CARRIED, 合并成一组
        # 这样异侧2桌也能多杯携带, 省去回吧台
        if (len(groups) == 2 and len(groups[0]) == 1 and len(groups[1]) == 1
                and len(tasks) <= self._env.MAX_CARRIED):
            groups = [tasks]

        # 按组生成步骤
        steps = []
        step_id = 0
        loc = current_loc
        total_cost = 0.0
        total_distance = 0.0
        bar_visits = 0

        for group in groups:
            # 导航到吧台
            dist = self._env._get_distance(loc, 'bar')
            if dist > 0.01:
                steps.append(ExecutionStep(
                    step_id=step_id, action='navigate', target='bar',
                    description='导航到吧台', estimated_cost=dist,
                ))
                step_id += 1
                total_cost += dist
                total_distance += dist
                loc = 'bar'
                bar_visits += 1

            # 抓取组内所有杯 (多杯时标记 dual=True 启用双臂并行)
            multi_cup = len(group) > 1
            for i, task in enumerate(group):
                cup_name = '热咖啡' if task.cup_type == 'hot' else '冰咖啡'
                grab_meta = {
                    'cup_type': task.cup_type,
                    'target_table': task.target_table,
                }
                if multi_cup and i == 0:
                    grab_meta['dual'] = True
                steps.append(ExecutionStep(
                    step_id=step_id, action='grab', target='bar',
                    description=f'抓取{cup_name} (送往{task.target_table}号桌)',
                    estimated_cost=2.0,
                    metadata=grab_meta,
                ))
                step_id += 1
                total_cost += 2.0

            # TSP 贪心排序: 从吧台出发, 每次选最近的未访问桌
            remaining = list(group)
            while remaining:
                best_task = min(remaining,
                                key=lambda t: self._env._get_distance(loc, t.target_name))
                remaining.remove(best_task)

                # 导航到目标桌
                dist = self._env._get_distance(loc, best_task.target_name)
                if dist > 0.01:
                    steps.append(ExecutionStep(
                        step_id=step_id, action='navigate',
                        target=best_task.target_name,
                        description=f'导航到 {best_task.target_table} 号桌',
                        estimated_cost=dist,
                    ))
                    step_id += 1
                    total_cost += dist
                    total_distance += dist
                    loc = best_task.target_name

                # 放置
                cup_name = '热咖啡' if best_task.cup_type == 'hot' else '冰咖啡'
                steps.append(ExecutionStep(
                    step_id=step_id, action='place',
                    target=best_task.target_name,
                    description=f'在 {best_task.target_table} 号桌放置{cup_name}',
                    estimated_cost=2.0,
                ))
                step_id += 1
                total_cost += 2.0

        # 返回 home
        dist = self._env._get_distance(loc, 'home')
        if dist > 0.01:
            steps.append(ExecutionStep(
                step_id=step_id, action='navigate', target='home',
                description='返回待命位置', estimated_cost=dist,
            ))
            total_cost += dist
            total_distance += dist

        return ExecutionPlan(
            steps=steps, total_cost=total_cost,
            total_distance=total_distance,
            delivery_distance=self._compute_delivery_distance(steps),
            bar_visits=bar_visits,
            trip_count=len(groups),  # 空间感知: 每组是一次 Trip
            min_trips=self._compute_min_trips(tasks),
            task_ids=[t.task_id for t in tasks],
            strategy='spatial_aware',
        )

    # -------------------------------------------------------------- #
    #  对比评估 (量化)
    # -------------------------------------------------------------- #

    def compare_strategies(self, tasks: List[DeliveryTask],
                           current_loc: str = 'home') -> Dict[str, ExecutionPlan]:
        """对比不同调度策略, 输出量化指标。"""
        results = {}

        # 顺序调度 (基线)
        results['sequential'] = self.schedule_sequential(tasks, current_loc)

        # 空间感知调度 (启发式)
        results['spatial_aware'] = self.schedule_spatial_aware(tasks, current_loc)

        # RL 调度
        results['rl'] = self.schedule_with_rl(tasks, current_loc)

        # 概率时间预测 + deadline 满足率 (如果有 deadline)
        deadlines = [t.deadline for t in tasks if t.deadline > 0]
        if deadlines:
            min_deadline = min(deadlines)
            self._print_time_prediction(results, min_deadline)
            self._compute_deadline_metrics(results, tasks)

        # 打印对比
        print('\n' + '=' * 70)
        print('  调度策略量化对比')
        print('=' * 70)

        seq_plan = results['sequential']
        for name, plan in results.items():
            dist_improve = ((seq_plan.total_distance - plan.total_distance)
                            / seq_plan.total_distance * 100
                            if seq_plan.total_distance > 0 else 0)
            cost_improve = ((seq_plan.total_cost - plan.total_cost)
                            / seq_plan.total_cost * 100
                            if seq_plan.total_cost > 0 else 0)
            delivery_improve = ((seq_plan.delivery_distance - plan.delivery_distance)
                                / seq_plan.delivery_distance * 100
                                if seq_plan.delivery_distance > 0 else 0)
            bar_reduce = seq_plan.bar_visits - plan.bar_visits

            print(f'\n  [{name}]')
            print(f'    总距离: {plan.total_distance:.2f}m  '
                  f'(vs顺序 {dist_improve:+.1f}%)')
            print(f'    配送段距离: {plan.delivery_distance:.2f}m  '
                  f'(vs顺序 {delivery_improve:+.1f}%)  ← 核心指标')
            print(f'    总代价: {plan.total_cost:.2f}  '
                  f'(vs顺序 {cost_improve:+.1f}%)')
            print(f'    吧台访问: {plan.bar_visits}次  '
                  f'(vs顺序 减少{bar_reduce}次)')
            print(f'    Trip次数: {plan.trip_count}/{plan.min_trips}  '
                  f'({"最优" if plan.trip_count == plan.min_trips else "可优化"})')
            print(f'    步骤数: {len(plan)}')
            print(f'    策略: {plan.strategy}')

        return results

    # -------------------------------------------------------------- #
    #  辅助方法
    # -------------------------------------------------------------- #

    def _actions_to_steps(self, action_sequence: List[Tuple[int, dict]],
                          start_loc: str) -> List[ExecutionStep]:
        """Convert navigation and explicit pickup actions to robot steps."""
        steps = []
        step_id = 0
        current_loc = start_loc
        index = 0
        while index < len(action_sequence):
            action, info = action_sequence[index]
            if action >= self._env.NUM_LOCATIONS:
                grab_events = []
                while (index < len(action_sequence)
                       and action_sequence[index][0] >= self._env.NUM_LOCATIONS):
                    grab_events.extend(
                        event for event in action_sequence[index][1].get('events', [])
                        if event.startswith('grab_'))
                    index += 1
                orders = []
                for event in grab_events:
                    cup_type, table_num = event.replace('grab_', '').split('_table')
                    orders.append({
                        'cup_type': cup_type,
                        'target_table': int(table_num),
                    })
                names = [
                    f"{order['target_table']}号桌"
                    f"{'热咖啡' if order['cup_type'] == 'hot' else '冰咖啡'}"
                    for order in orders
                ]
                dual = len(orders) > 1
                steps.append(ExecutionStep(
                    step_id=step_id,
                    action='grab',
                    target='bar',
                    description=('双臂抓取' if dual else '抓取') + '、'.join(names),
                    estimated_cost=3.0 if dual else 2.0,
                    metadata={'dual': dual, 'orders': orders},
                ))
                step_id += 1
                continue

            target = self.LOCATION_NAMES[action]
            events = info.get('events', [])
            dist = self._env._get_distance(current_loc, target)
            if dist > 0.01:
                steps.append(ExecutionStep(
                    step_id=step_id,
                    action='navigate',
                    target=target,
                    description=f'导航到 {target}',
                    estimated_cost=dist,
                ))
                step_id += 1
                current_loc = target
            for event in (e for e in events if e.startswith('deliver_table')):
                table_num = event.replace('deliver_table', '')
                steps.append(ExecutionStep(
                    step_id=step_id,
                    action='place',
                    target=f'table{table_num}',
                    description=f'在 {table_num} 号桌放置咖啡',
                    estimated_cost=2.0,
                ))
                step_id += 1
            index += 1

        return steps

    def _count_bar_visits(self, action_sequence: List[Tuple[int, dict]]) -> int:
        """Count contiguous pickup groups, each representing one bar visit."""
        count = 0
        previous_was_pickup = False
        for action, _info in action_sequence:
            is_pickup = action >= self._env.NUM_LOCATIONS
            if is_pickup and not previous_was_pickup:
                count += 1
            previous_was_pickup = is_pickup
        return count

    def _compute_min_trips(self, tasks: List[DeliveryTask]) -> int:
        """
        计算最少需要的 Trip 次数 (理论下限)。

        min_trips = ceil(总任务数 / MAX_CARRIED)
        这是容量约束下的最优分批数。
        """
        if not tasks:
            return 0
        return math.ceil(len(tasks) / self._env.MAX_CARRIED)

    def _compute_delivery_distance(self, steps: List[ExecutionStep]) -> float:
        """
        计算配送段距离 (排除 home→bar 和 last_table→home 的固定段)。

        配送段 = bar→table1→bar→table2→... 的可变部分
        固定段 = home→bar (首次出发) + last_table→home (最终返回)
        这样能更准确地反映调度策略的优化效果。
        """
        delivery_dist = 0.0
        for step in steps:
            if step.action != 'navigate':
                continue
            # 排除: 第一个 navigate(通常是 home→bar) 和最后一个 navigate(通常是 →home)
            if step.target == 'home':
                continue
            # 第一个 bar 也排除 (home→bar 是固定段)
            if step.target == 'bar' and delivery_dist == 0:
                continue
            delivery_dist += step.estimated_cost
        return delivery_dist

    def _same_side(self, loc_a: str, loc_b: str) -> bool:
        """判断两个位置是否在同一空间聚类。"""
        for cluster in self.SPATIAL_CLUSTERS.values():
            if loc_a in cluster and loc_b in cluster:
                return True
        return False

    def _print_time_prediction(self, strategies: dict, deadline: float):
        """打印概率时间预测结果。"""
        print(f'\n  --- 概率时间预测 (deadline={deadline:.0f}s) ---')

        for name, plan in strategies.items():
            subtasks = []
            prev_loc = 'home'
            for step in plan.steps:
                if step.action == 'navigate':
                    subtasks.append(('navigate', prev_loc, step.target))
                    prev_loc = step.target
                elif step.action == 'grab':
                    subtasks.append(('grab', 'bar', 'bar'))
                elif step.action == 'place':
                    subtasks.append(('place', prev_loc, prev_loc))

            if subtasks:
                total_mean, total_std = self.time_predictor.predict_task_duration(
                    subtasks)
                prob = self.time_predictor.predict_completion_prob(
                    subtasks, deadline)
                risk = self.time_predictor._risk_level(prob)
                print(f'    [{name}] 预计耗时: {total_mean:.1f}±{total_std:.1f}s, '
                      f'P(≤{deadline:.0f}s)={prob:.1%}, 风险={risk}')

    def _compute_deadline_metrics(self, strategies: dict,
                                   tasks: List[DeliveryTask]):
        """计算各策略的 deadline 满足率指标。"""
        print(f'\n  --- Deadline 满足率分析 ---')

        task_deadlines = {t.target_name: t.deadline for t in tasks if t.deadline > 0}
        if not task_deadlines:
            return

        for name, plan in strategies.items():
            satisfied_count = 0
            total_count = len(task_deadlines)
            cumulative_time = 0.0
            task_completion_times = {}

            for step in plan.steps:
                if step.action == 'navigate':
                    dist = step.estimated_cost
                    speed = TimePredictor.DEFAULT_NAV_SPEED
                    cumulative_time += dist / max(speed, 0.01)
                elif step.action in ('grab', 'place'):
                    if step.action == 'grab':
                        cumulative_time += TimePredictor.DEFAULT_GRAB_TIME
                    else:
                        cumulative_time += TimePredictor.DEFAULT_PLACE_TIME
                        target = step.target
                        if target in task_deadlines:
                            task_completion_times[target] = cumulative_time

            for target, deadline in task_deadlines.items():
                if target in task_completion_times:
                    if task_completion_times[target] <= deadline:
                        satisfied_count += 1

            satisfaction_rate = satisfied_count / total_count if total_count > 0 else 0

            plan.deadline_satisfaction = satisfaction_rate
            plan.task_completion_times = task_completion_times

            print(f'    [{name}] Deadline满足率: {satisfied_count}/{total_count} '
                  f'({satisfaction_rate:.0%})')
            for target, ct in task_completion_times.items():
                dl = task_deadlines[target]
                status = '✓' if ct <= dl else '✗'
                print(f'      {target}: 完成@{ct:.1f}s, deadline={dl:.0f}s {status}')
