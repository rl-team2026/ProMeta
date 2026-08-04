"""
rl_delivery.py — 单智能体主入口（数据采集 + 场景理解 + 任务规划 + RL执行）

完整流程:
    1. 数据采集: 加载空间数据，构建场景图，记录导航代价
    2. 场景理解: 构建空间拓扑图 + 语义嵌入
    3. 任务规划: LLM 分解用户请求为子任务，RL 智能体决定执行顺序
    4. RL 执行: 按照调度计划驱动 Navigator + Serve 执行

使用:
    # 完整模式 (聊天交互 + RL调度 + 实际执行)
    python rl_delivery.py

    # 仅训练 RL 智能体
    python rl_delivery.py --mode train --episodes 500

    # 仅评估 RL 智能体
    python rl_delivery.py --mode eval

    # 仿真模式 (不连接实际机器人)
    python rl_delivery.py --mode sim
"""

import sys
import os
import json
import math
import time
import threading
import argparse
from typing import List, Tuple

import rclpy
from rclpy.executors import SingleThreadedExecutor

# 项目根目录
ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT_DIR)
from config import Config

# 导航能力 (navigation)
sys.path.insert(0, os.path.join(ROOT_DIR, 'navigation'))
from navigator import Navigator

# 抓取/放置能力 (manipulation)
sys.path.insert(0, os.path.join(ROOT_DIR, 'manipulation'))
from serve import Serve

# 新增模块 (integration)
from scene_model import SceneModel
from rl_agent import CafeRLEnv, DQNAgent, DeliveryTask, HAS_TORCH, train
from task_planner import TaskPlanner, ExecutionPlan, ExecutionStep
from time_predictor import TimePredictor, ObstacleDetector, ObstacleInfo, ReplanMonitor

try:
    from rabo_dev_kit import Chat, RemoteControl
except ModuleNotFoundError:
    Chat = None
    RemoteControl = None
    print('[导入] rabo_dev_kit 未就绪, Chat/RemoteControl 不可用 (不影响 eval/train 模式)')

# ─── 配置 ───
POINTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'points.txt')
MAP_PATH = os.path.join(ROOT_DIR, 'navigation', 'maps', 'map.yaml')
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'cafe_dqn_model_revision.pth')
RECORDS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'nav_record.json')

SESSION_ID = 'rl_delivery_001'


# ------------------------------------------------------------------ #
#  LLM 对话 Prompt
# ------------------------------------------------------------------ #

SYSTEM_PROMPT = """\
你是一个咖啡厅服务机器人的对话助手。你的任务是从用户的回答中提取配送信息。

咖啡厅有 6 张桌子，编号 1 到 6。提供热咖啡和冰咖啡两种选择。

规则:
- 用户可能一次点多个配送，比如"3号桌冰咖啡，5号桌热咖啡"
- 你需要同时提取所有桌号和咖啡类型
- 如果用户提到时间限制(如"30秒内"、"尽快"), 提取deadline(秒数)
- 如果没有明确时间限制, deadline填0
- 如果两个信息都能确定，回复: {"tasks": [{"task_id": 0, "table": 桌号, "cup_type": "hot"/"ice", "deadline": 秒数}, ...], "reply": "回复文本", "all_confirmed": false}
- 如果信息不完整，缺失字段填 null，追问缺失信息
- reply 中的文本要自然友好
- 只输出 JSON，不要输出其他内容
"""


def parse_llm_response(response: str) -> dict:
    """从 LLM 回复中解析 JSON。"""
    text = response.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1] if '\n' in text else text[3:]
        if text.endswith('```'):
            text = text[:-3]
        text = text.strip()
    if text.startswith('json'):
        text = text[4:].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"tasks": [], "reply": response, "all_confirmed": False}


# ------------------------------------------------------------------ #
#  单智能体主类
# ------------------------------------------------------------------ #

class RLAgentBot:
    """
    单智能体咖啡配送机器人。

    集成: 数据采集 + 场景理解 + 任务规划 + RL执行
    """

    def __init__(self, points_file: str, model_path: str = None,
                 records_path: str = None, enable_chat: bool = True):
        # ── 场景理解 ──
        self.scene = SceneModel(points_file=points_file)
        self.scene.load_records(records_path or RECORDS_PATH)
        self.scene.build_graph()

        # ── RL 智能体 ──
        self.rl_agent = None
        if HAS_TORCH:
            env_tmp = CafeRLEnv(scene_model=self.scene)
            agent = DQNAgent(
                state_dim=env_tmp.state_dim,
                action_dim=env_tmp.action_dim,
            )
            loaded = False
            if model_path and os.path.exists(model_path):
                loaded = agent.load_model(model_path)
            elif os.path.exists(MODEL_PATH):
                loaded = agent.load_model(MODEL_PATH)
            if loaded:
                self.rl_agent = agent
                print('[RL] 已加载训练模型')
            else:
                print('[RL] 模型未训练, 使用贪心调度策略')

        # ── 任务规划器 (加载已有的时间校准数据) ──
        time_predictor = TimePredictor()
        history_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'time_history.json')
        if os.path.exists(history_path):
            time_predictor.load_history(history_path)
            print(f'[时间预测] 已加载校准数据: {history_path}')

        self.planner = TaskPlanner(
            scene_model=self.scene,
            rl_agent=self.rl_agent,
            time_predictor=time_predictor,
        )

        # ── 硬件接口 ──
        self.nav = None
        self.serve = None

        # ── 障碍物检测器 ──
        self.obstacle_detector = ObstacleDetector(
            laser_topic='/scan',
            robot_radius=Config.ROBOT_RADIUS,
        )

        # ── 重规划监控器 ──
        self.replan_monitor = ReplanMonitor(
            predictor=self.planner.time_predictor,
            confidence=0.7,
            check_interval=1,
        )

        # ── 聊天接口 (仅在 enable_chat=True 时初始化，需要 ROS2 环境) ──
        self._enable_chat = enable_chat
        self.llm = None
        self.rc = None
        if enable_chat:
            self.llm = Chat(system_prompt=SYSTEM_PROMPT) if Chat else None
            if self.llm is None:
                print('[RLAgentBot] 未加载 rabo_dev_kit, Chat不可用 (仅全自动模式)')
            self.rc = RemoteControl(
                remote_id=Config.REMOTE_ID,
                callback=self._on_remote_data,
            ) if RemoteControl else None
        self.messages = []
        self._pending_tasks: List[DeliveryTask] = []
        self._waiting_confirm = False
        self._waiting_replan = False
        self._replan_just_handled = False
        self._replan_event = threading.Event()
        self._replan_decision = None
        self._mission_deadline: float = 0.0
        self._done = threading.Event()
        self._greeted = False

    # -------------------------------------------------------------- #
    #  聊天交互
    # -------------------------------------------------------------- #

    def send_greeting(self):
        if self._greeted:
            return
        self._greeted = True
        greeting = '您好！我是智能配送机器人，支持多桌配送。请告诉我您要什么咖啡、送到几号桌？'
        self._send_reply(greeting)

    def _send_reply(self, text):
        if self.rc:
            self.rc.send(Config.CHAT_WIDGET_ID, text)
        print(f'机器人: {text}')

    def _on_remote_data(self, data):
        chat_data = data.get(Config.CHAT_WIDGET_ID)
        if not chat_data:
            return
        user_input = chat_data.get('value', '').strip()
        if not user_input:
            return

        print(f'用户: {user_input}')

        if self._replan_just_handled:
            print('  [重规划] 忽略迟到消息 (重规划已自动处理)')
            self._replan_just_handled = False
            return

        if self._waiting_replan:
            self._handle_replan_response(user_input)
        elif self._waiting_confirm:
            self._handle_confirm(user_input)
        else:
            self._handle_chat(user_input)

    def _handle_chat(self, user_input):
        self.messages.append({"role": "user", "content": user_input})
        response = self.llm.chat(self.messages, session_id=SESSION_ID)
        result = parse_llm_response(response)

        reply = result.get("reply", response)
        tasks_data = result.get("tasks", [])

        # 解析任务 (支持 deadline)
        new_tasks = []
        for t in tasks_data:
            if t.get('table') is not None and t.get('cup_type') is not None:
                deadline = float(t.get('deadline', 0) or 0)
                new_tasks.append(DeliveryTask(
                    task_id=len(self._pending_tasks) + len(new_tasks),
                    cup_type=t['cup_type'],
                    target_table=int(t['table']),
                    deadline=deadline,
                ))

        if new_tasks:
            self._pending_tasks.extend(new_tasks)
            # 生成确认消息 (含时间预测)
            task_descs = []
            has_deadline = False
            for t in new_tasks:
                cup_name = '热咖啡' if t.cup_type == 'hot' else '冰咖啡'
                if t.deadline > 0:
                    task_descs.append(f'{t.target_table}号桌{cup_name}({t.deadline:.0f}秒内)')
                    has_deadline = True
                else:
                    task_descs.append(f'{t.target_table}号桌{cup_name}')

            confirm_msg = f'好的，我确认一下——' + '、'.join(task_descs) + '，对吗？'

            # 如果有 deadline, 给出时间预测反馈
            if has_deadline and self.planner.time_predictor:
                min_deadline = min(t.deadline for t in new_tasks if t.deadline > 0)
                plan = self.planner.schedule_with_rl(new_tasks, 'home')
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
                    total_mean, total_std = self.planner.time_predictor.predict_task_duration(
                        subtasks)
                    prob = self.planner.time_predictor.predict_completion_prob(
                        subtasks, min_deadline)
                    confirm_msg += f'\n⏱ 预计耗时{total_mean:.1f}秒, '
                    confirm_msg += f'在{min_deadline:.0f}秒内完成概率{prob:.0%}'

            self._waiting_confirm = True
            self._send_reply(confirm_msg)
        else:
            self._send_reply(reply)

        self.messages.append({"role": "assistant", "content": response})

    _CONFIRM_WORDS = {'对', '是', '是的', '好', '好的', '没错', '确认', '嗯', '行',
                       '可以', '对的', 'yes', 'ok', 'y', '确定', '就是', '没问题'}
    _DENY_WORDS = {'不', '不是', '不对', '错', '换', '改', 'no', '不要'}

    def _handle_confirm(self, user_input):
        self._waiting_confirm = False
        text = user_input.strip().lower()

        confirmed = any(w in text for w in self._CONFIRM_WORDS)
        denied = any(w in text for w in self._DENY_WORDS)

        if denied or (not confirmed):
            self._send_reply('好的，那请您重新告诉我要什么咖啡、送到几号桌呢？')
            self._pending_tasks.clear()
        else:
            task_descs = []
            for t in self._pending_tasks:
                cup_name = '热咖啡' if t.cup_type == 'hot' else '冰咖啡'
                task_descs.append(f'{t.target_table}号桌{cup_name}')
            self._send_reply(f'收到！正在为您规划最优配送路线：' + '、'.join(task_descs))
            self._done.set()

    def wait_for_tasks(self, timeout=1800):
        self._done.wait(timeout=timeout)
        return self._pending_tasks if self._pending_tasks else None

    # -------------------------------------------------------------- #
    #  重规划用户反馈 (Human-in-the-loop)
    # -------------------------------------------------------------- #

    def _handle_replan_response(self, user_input: str):
        """处理用户对重规划请求的回复。"""
        self._waiting_replan = False
        text = user_input.strip().lower()

        if '延长到' in text:
            try:
                new_deadline = float(text.split('延长到')[1].split('秒')[0])
                self._replan_decision = {'action': 'extend', 'new_deadline': new_deadline}
                self._send_reply(f'收到, 已将deadline延长到 {new_deadline:.0f}秒, 继续执行')
            except (ValueError, IndexError):
                self._send_reply('格式不正确, 请回复 "延长到XX秒" (如: 延长到60秒)')
                self._waiting_replan = True
                return
        elif '取消' in text:
            self._replan_decision = {'action': 'cancel'}
            self._send_reply('收到, 将取消低优先级任务, 专注核心配送')
        elif '继续' in text or '不管' in text:
            self._replan_decision = {'action': 'continue'}
            self._send_reply('收到, 继续按当前计划执行')
        else:
            self._send_reply('请选择: "延长到XX秒" / "取消" / "继续"')
            self._waiting_replan = True
            return

        self._replan_event.set()

    def _request_replan_decision(self, replan_info: dict, timeout: float = 30.0) -> dict:
        """
        向用户发送重规划请求并等待回复。

        返回决策字典: {'action': 'extend'/'cancel'/'continue', ...}
        超时则根据风险等级自动决策。
        """
        reason = replan_info.get('replan_reason', '未知原因')
        actions = replan_info.get('suggested_actions', [])
        prob = replan_info.get('completion_prob', 0)
        obstacle_desc = replan_info.get('obstacle_info', {}).get('description', '')

        msg = f'🚧 障碍物检测: {obstacle_desc}\n'
        msg += f'⏱ 时间风险: {reason}\n'
        msg += f'📊 完成概率: {prob:.0%}\n'
        msg += f'💡 建议: {", ".join(actions[:2])}\n'
        msg += '请选择:\n'
        msg += '  1. 延长时间 - 回复 "延长到XX秒"\n'
        msg += '  2. 取消低优先级任务 - 回复 "取消"\n'
        msg += '  3. 继续执行 - 回复 "继续"'

        self._send_reply(msg)

        self._waiting_replan = True
        self._replan_event.clear()
        self._replan_decision = None

        decided = self._replan_event.wait(timeout=timeout)
        self._waiting_replan = False

        if not decided:
            self._replan_just_handled = True
            if prob < 0.3:
                auto_decision = {'action': 'cancel'}
                self._send_reply('⏰ 等待超时, 风险极高, 自动取消低优先级任务')
            elif prob < 0.5:
                remaining = replan_info.get('remaining', 60)
                auto_extend = remaining * 1.5
                auto_decision = {'action': 'extend', 'new_deadline': auto_extend}
                self._send_reply(f'⏰ 等待超时, 风险较高, 自动延长deadline到{auto_extend:.0f}秒')
            else:
                auto_decision = {'action': 'continue'}
                self._send_reply('⏰ 等待超时, 风险可控, 继续执行')
            return auto_decision

        return self._replan_decision

    def _cancel_low_priority_tasks(self, tasks: List[DeliveryTask]) -> List[DeliveryTask]:
        """取消低优先级任务 (deadline最宽松的), 返回保留的任务列表。"""
        if len(tasks) <= 1:
            return tasks

        sorted_tasks = sorted(tasks, key=lambda t: t.deadline if t.deadline > 0 else float('inf'))
        keep_count = max(1, len(tasks) // 2)
        kept = sorted_tasks[:keep_count]
        cancelled = sorted_tasks[keep_count:]

        cancel_descs = []
        for t in cancelled:
            cup_name = '热咖啡' if t.cup_type == 'hot' else '冰咖啡'
            cancel_descs.append(f'{t.target_table}号桌{cup_name}')

        if cancel_descs:
            self._send_reply(f'已取消低优先级任务: {", ".join(cancel_descs)}')

        return kept

    # -------------------------------------------------------------- #
    #  RL 调度 + 执行
    # -------------------------------------------------------------- #

    def execute_with_rl(self, tasks: list):
        """
        使用 RL 智能体调度并执行配送任务。

        流程:
            1. TaskPlanner 生成执行计划 (RL调度)
            2. 按计划步骤驱动 Navigator + Serve
            3. 每步记录导航数据 (数据采集)
            4. 障碍物检测 + 在线重规划
            5. 更新场景模型
        """
        if not tasks:
            print('[RL] 无任务可执行')
            return

        # 计算 mission deadline
        deadlines = [t.deadline for t in tasks if t.deadline > 0]
        self._mission_deadline = min(deadlines) if deadlines else 0.0

        # 启动重规划监控器
        if self._mission_deadline > 0:
            self.replan_monitor.start_mission(self._mission_deadline)

        # 生成执行计划
        current_loc = 'home'
        if self.nav:
            x, y, yaw = self.nav.get_pose()
            if x is not None:
                current_loc = self._nearest_location(x, y)

        plan = self.planner.schedule_with_rl(tasks, current_loc)

        print(f'\n[RL] 执行计划 (策略: {plan.strategy}):')
        for step in plan.steps:
            print(f'  Step {step.step_id}: {step.description} '
                  f'(代价={step.estimated_cost:.2f})')
        print(f'  总预估代价: {plan.total_cost:.2f}')

        # 构建最优路线显示
        route_locations = [current_loc]
        for step in plan.steps:
            if step.action == 'navigate':
                route_locations.append(step.target)
        route_str = ' → '.join(route_locations)
        self._send_reply(f'已为您规划最优路线: {route_str}')

        # 任务执行循环 (支持重规划)
        remaining_tasks = list(tasks)

        while remaining_tasks:
            plan = self.planner.schedule_with_rl(remaining_tasks, current_loc)
            print(f'\n[RL] --- 当前轮次计划 (剩余{len(remaining_tasks)}任务, 起点={current_loc}) ---')
            for s in plan.steps:
                print(f'  Step {s.step_id}: [{s.action}] {s.description} '
                      f'-> target={s.target}, meta={s.metadata}')
            print(f'[RL] ----------------------------------------')

            replan_triggered = False
            for step in plan.steps:
                try:
                    # 跳过"返回 home"步骤: 由循环外部统一处理
                    # 否则机器人会带着咖啡回待命位置
                    if step.action == 'navigate' and step.target == 'home':
                        continue

                    if step.action == 'navigate':
                        obstacle_info, nav_success = self._execute_navigate(
                            step, current_loc)
                        print(f'  [导航] {current_loc} -> {step.target}: '
                              f'success={nav_success}, obstacle={obstacle_info.detected}, '
                              f'duration_infer={obstacle_info.obstacle_type}')

                        # 仅在导航成功时更新当前位置
                        if nav_success:
                            current_loc = step.target
                        else:
                            # 导航失败: 从机器人真正位置重新获取 current_loc
                            if self.nav:
                                x, y, _ = self.nav.get_pose()
                                if x is not None:
                                    current_loc = self._nearest_location(x, y)

                        # 障碍物检测 + 自动重规划决策 (不阻塞主线程)
                        if (obstacle_info.detected and obstacle_info.in_path
                                and self._mission_deadline > 0):
                            should_replan, replan_info = self._check_obstacle_and_replan(
                                obstacle_info, plan, step, current_loc)
                            if should_replan:
                                # 自动决策: 绝不阻塞主线程等待用户输入
                                # 机械臂可能正拿着可乐, 阻塞会导致姿态偏移和掉落
                                prob = replan_info.get('completion_prob', 0.5)
                                if prob < 0.3:
                                    # 高风险: 自动取消低优先级任务, 清空臂后重规划
                                    self._send_reply(
                                        '⚠️ 检测到障碍物, 完成概率仅{:.0f}%, '
                                        '自动取消低优先级任务'.format(prob * 100))
                                    kept = self._cancel_low_priority_tasks(remaining_tasks)
                                    remaining_tasks.clear()
                                    remaining_tasks.extend(kept)
                                    self.replan_monitor.start_mission(self._mission_deadline)
                                    replan_triggered = True
                                    if self.serve and hasattr(self.serve, 'release_all'):
                                        self.serve.release_all()
                                    if self.nav:
                                        x, y, _ = self.nav.get_pose()
                                        if x is not None:
                                            current_loc = self._nearest_location(x, y)
                                    break
                                else:
                                    # 中等风险: 保持原deadline并重新计算任务顺序
                                    self._send_reply(
                                        '⚠️ 检测到障碍物, 完成概率{:.0f}%, '
                                        '正在保持原时限重新规划'.format(prob * 100))
                                    replan_triggered = True
                                    break

                    elif step.action == 'grab':
                        self._execute_grab(step)
                    elif step.action == 'place':
                        # 双杯模式下的智能放置: 多桌用单臂交替, 同桌用双臂
                        if getattr(self.serve, '_dual_mode', False):
                            remaining_places = sum(
                                1 for s in plan.steps
                                if s.step_id > step.step_id and s.action == 'place')
                            if remaining_places > 0:
                                # 多桌配送: 单臂交替放置
                                use_left = not self.serve._last_use_left
                                self.serve._last_use_left = use_left
                                side = '左' if use_left else '右'
                                print(f'  [双杯] 多桌: 使用{side}臂放置 {step.target}')
                                try:
                                    self.serve.place_cup(use_left=use_left)
                                except Exception as e:
                                    print(f'  [警告] {side}臂放置失败: {e}')
                                    self.serve.place_cup()
                                if remaining_places == 1:
                                    # 最后一步前: 为下一步设置正确手臂方向
                                    self.serve._last_use_left = not use_left
                                    self.serve._dual_mode = False
                            else:
                                # 同桌配送: 双臂同时放置
                                print(f'  [双杯] 同桌: 双臂放置 {step.target}')
                                try:
                                    self.serve.place_cup_dual()
                                except Exception as e:
                                    print(f'  [警告] 双臂放置失败: {e}, 回退单臂')
                                    self.serve.place_cup()
                                self.serve._dual_mode = False
                        else:
                            # 防止 _dual_mode 意外残留
                            if (getattr(self.serve, '_dual_mode', False)
                                    and len(remaining_tasks) <= 1):
                                print(f'  [防护] _dual_mode 残留, 单任务场景强制重置')
                                self.serve._dual_mode = False
                            self._execute_place(step)
                        # 从剩余任务中移除已完成的任务
                        target = step.target
                        remaining_tasks = [
                            t for t in remaining_tasks
                            if t.target_name != target]

                    if (self._mission_deadline > 0 and not replan_triggered):
                        remaining_subtasks = self._remaining_subtasks_after(
                            plan, step, current_loc)
                        if remaining_subtasks:
                            replan_info = self.replan_monitor.on_subtask_complete(
                                remaining_subtasks)
                            if replan_info:
                                prob = replan_info.get('completion_prob', 0.0)
                                self._send_reply(
                                    '⏱️ 在线评估: 按时完成概率{:.0f}%, '
                                    '正在重新规划剩余任务'.format(prob * 100))
                                if prob < 0.3:
                                    kept = self._cancel_low_priority_tasks(
                                        remaining_tasks)
                                    remaining_tasks.clear()
                                    remaining_tasks.extend(kept)
                                replan_triggered = True
                                break
                except Exception as e:
                    print(f'[RL] 步骤 {step.step_id} 执行失败: {e}')
                    continue

            # 若未触发重规划且所有任务已完成, 退出循环
            # 若未触发重规划但仍有剩余任务, 说明某些步骤静默失败, 重新规划
            if not replan_triggered:
                if remaining_tasks:
                    print(f'[RL] 当前计划执行完毕, 但仍有 {len(remaining_tasks)} 个未完成任务, '
                          f'重新规划...')
                    continue
                break

        # 返回 home
        home_pos = self.scene.get_location_coord('home')
        if home_pos and self.nav:
            self._send_reply('配送完成，正在返回待命位置...')
            start_time = time.time()
            start_pose = self.nav.get_pose()
            success = self.nav.nav_to(*home_pos)
            duration = time.time() - start_time
            if start_pose[0] is not None:
                dist = math.sqrt(
                    (home_pos[0] - start_pose[0]) ** 2 +
                    (home_pos[1] - start_pose[1]) ** 2
                )
                self.scene.record_navigation(
                    current_loc, 'home', dist, duration, success)

        # 打印障碍物检测摘要
        if self.obstacle_detector.get_obstacle_summary()['total_detected'] > 0:
            summary = self.obstacle_detector.get_obstacle_summary()
            print(f'\n[障碍物检测] 本次任务共检测到 {summary["total_detected"]} 次障碍')
            if self.replan_monitor.replan_count > 0:
                print(f'[重规划] 共触发 {self.replan_monitor.replan_count} 次重规划')

        self._send_reply('所有配送任务完成！祝您用餐愉快！')
        print('\n[RL] 全部配送完成!')

        # 保存导航记录
        self.scene.save_records(RECORDS_PATH)

        # 保存时间预测模型的历史数据 (校准后的真实耗时)
        if self.planner.time_predictor:
            history_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'time_history.json')
            self.planner.time_predictor.save_history(history_path)
            print(f'[时间预测] 历史数据已保存到 {history_path}')

            # 打印校准后的时间参数
            stats = self.planner.time_predictor._stats
            nav_key = 'navigate'
            grab_key = 'grab'
            place_key = 'place'
            if nav_key in stats and stats[nav_key].count > 0:
                print(f'  导航速度: {stats[nav_key].mean:.2f}±{stats[nav_key].std:.2f} m/s '
                      f'(基于{stats[nav_key].count}次记录)')
            if grab_key in stats and stats[grab_key].count > 0:
                print(f'  抓取耗时: {stats[grab_key].mean:.2f}±{stats[grab_key].std:.2f}s '
                      f'(基于{stats[grab_key].count}次记录)')
            if place_key in stats and stats[place_key].count > 0:
                print(f'  放置耗时: {stats[place_key].mean:.2f}±{stats[place_key].std:.2f}s '
                      f'(基于{stats[place_key].count}次记录)')

    def _check_obstacle_and_replan(self, obstacle_info: ObstacleInfo,
                                    plan: ExecutionPlan,
                                    current_step: ExecutionStep,
                                    current_loc: str) -> Tuple[bool, dict]:
        """检查障碍物是否触发重规划。"""
        remaining_subtasks = self._remaining_subtasks_after(
            plan, current_step, current_loc)
        if not remaining_subtasks:
            return False, {}

        elapsed = self.replan_monitor.get_elapsed_time()
        should_replan, info = self.replan_monitor.check_replan_with_obstacle(
            remaining_subtasks, elapsed, self._mission_deadline, obstacle_info)

        return should_replan, info

    @staticmethod
    def _remaining_subtasks_after(plan: ExecutionPlan,
                                  current_step: ExecutionStep,
                                  current_loc: str) -> list:
        """Translate the unexecuted suffix of a plan into time-model tasks."""
        remaining_subtasks = []
        prev_loc = current_loc
        found_current = False
        for step in plan.steps:
            if step.step_id == current_step.step_id:
                found_current = True
                continue
            if not found_current:
                continue
            if step.action == 'navigate':
                remaining_subtasks.append(('navigate', prev_loc, step.target))
                prev_loc = step.target
            elif step.action == 'grab':
                remaining_subtasks.append(('grab', 'bar', 'bar'))
            elif step.action == 'place':
                remaining_subtasks.append(('place', prev_loc, prev_loc))
        return remaining_subtasks

    def _apply_replan_decision(self, decision: dict,
                                remaining_tasks: List[DeliveryTask],
                                replan_info: dict) -> bool:
        """应用用户的重规划决策, 返回是否需要重新规划路径。"""
        action = decision.get('action', 'continue')

        if action == 'extend':
            new_deadline = decision.get('new_deadline', self._mission_deadline * 1.5)
            self._mission_deadline = new_deadline
            for t in remaining_tasks:
                if t.deadline > 0:
                    t.deadline = max(t.deadline, new_deadline)
            # 使用 extend_deadline 而非 start_mission, 保持已用时间连续性
            self.replan_monitor.extend_deadline(new_deadline)
            # extend 时清理 _dual_mode 标记 (防止残留双杯模式干扰单杯放置)
            # 注意: 不能调用 release_all(), 因为机器人可能正拿着杯子
            if self.serve and hasattr(self.serve, '_dual_mode'):
                self.serve._dual_mode = False
            print(f'[重规划] deadline已延长到 {new_deadline:.0f}s, 继续当前计划')
            return False

        elif action == 'cancel':
            kept = self._cancel_low_priority_tasks(remaining_tasks)
            remaining_tasks.clear()
            remaining_tasks.extend(kept)
            self.replan_monitor.start_mission(self._mission_deadline)
            print(f'[重规划] 已取消低优先级任务, 保留 {len(kept)} 个任务')
            return True

        else:
            print('[重规划] 用户选择继续, 不做调整')
            return False

    def _execute_navigate(self, step: 'ExecutionStep', from_loc: str):
        """执行导航步骤并记录数据 (同时反馈给时间预测模型和障碍物检测器)。
        返回 (obstacle_info, success)。"""
        if not self.nav:
            print(f'  [模拟] {step.description}')
            return ObstacleInfo(detected=False, description='模拟模式'), True

        target_coord = self.scene.get_location_coord(step.target)
        if not target_coord:
            print(f'  [警告] 未知位置: {step.target}')
            return ObstacleInfo(detected=False, description='未知位置'), False

        self._send_reply(f'{step.description}...')

        # 导航前: 用激光雷达检查前方障碍 (可选)
        if self.obstacle_detector._laser_available:
            pre_check = self.obstacle_detector.check_forward_obstacles()
            if pre_check.detected and pre_check.in_path:
                print(f'  [障碍物] 导航前检测: {pre_check.description}')

        start_time = time.time()
        start_pose = self.nav.get_pose()
        success = self.nav.nav_to(*target_coord)
        duration = time.time() - start_time

        # 数据采集: 记录导航结果
        obstacle_info = ObstacleInfo(detected=False, description='导航正常')
        if start_pose[0] is not None:
            dist = math.sqrt(
                (target_coord[0] - start_pose[0]) ** 2 +
                (target_coord[1] - start_pose[1]) ** 2
            )
            self.scene.record_navigation(
                from_loc, step.target, dist, duration, success)

            # 障碍物检测: 基于导航耗时推断 (在时间采集之前)
            predicted_duration = dist / max(TimePredictor.DEFAULT_NAV_SPEED, 0.01)
            obstacle_info = self.obstacle_detector.infer_from_delay(
                predicted_duration, duration)

            # 反馈给时间预测模型: 仅当无障碍物时记录纯净导航耗时
            if self.planner.time_predictor and success:
                if obstacle_info.detected:
                    print(f'  [时间采集] {from_loc}→{step.target}: 跳过记录 '
                          f'(障碍耗时{duration:.1f}s, 预测{predicted_duration:.1f}s)')
                else:
                    self.planner.time_predictor.record_navigation(
                        from_loc, step.target, duration, dist)
                    speed = dist / max(duration, 0.01)
                    print(f'  [时间采集] 导航 {from_loc}→{step.target}: '
                          f'{duration:.1f}s, {dist:.2f}m, 速度={speed:.2f}m/s')

            if obstacle_info.detected:
                print(f'  [障碍物] {obstacle_info.description}')

            # 导航失败: 推断严重障碍
            if not success:
                obstacle_info = self.obstacle_detector.infer_from_nav_failure(
                    from_loc, step.target, predicted_duration)
                print(f'  [障碍物] 导航失败: {obstacle_info.description}')

        return obstacle_info, success

    def _execute_grab(self, step: 'ExecutionStep'):
        """执行抓取步骤并记录真实耗时 (支持多杯, 失败时回退单杯)。"""
        if not self.serve:
            print(f'  [模拟] {step.description}')
            if self.planner.time_predictor:
                self.planner.time_predictor.record_grab(
                    TimePredictor.DEFAULT_GRAB_TIME)
            return

        self._send_reply(f'{step.description}...')

        start_time = time.time()
        success = False

        # 判断是否需要双杯抓取: plan 显式标记 dual=True 且 Serve 支持
        need_dual = (step.metadata.get('dual', False)
                     and hasattr(self.serve, 'take_cup_dual'))
        if need_dual:
            try:
                success = self.serve.take_cup_dual()
            except Exception as e:
                print(f'  [警告] 双杯抓取异常: {e}, 回退到单杯')
                success = False

        # 双杯失败或不需要双杯, 回退到单杯
        if not success:
            try:
                success = self.serve.take_cup()
            except Exception as e:
                print(f'  [警告] 单杯抓取异常: {e}')
                success = False

        time.sleep(1)

        grab_duration = time.time() - start_time
        if self.planner.time_predictor:
            # 只记录成功抓取的耗时 (失败的可能只是检测时间, 不代表真实操作耗时)
            if success and grab_duration > 5.0:
                self.planner.time_predictor.record_grab(grab_duration)
                print(f'  [时间采集] 抓取耗时: {grab_duration:.1f}s ✓')
            else:
                print(f'  [时间采集] 抓取耗时: {grab_duration:.1f}s (未成功, 不记录)')

    def _execute_place(self, step: 'ExecutionStep'):
        """执行放置步骤并记录真实耗时 (支持多杯, 失败时回退单杯)。"""
        if not self.serve:
            print(f'  [模拟] {step.description}')
            if self.planner.time_predictor:
                place_loc = step.target if hasattr(step, 'target') and step.target else 'table'
                self.planner.time_predictor.record_place(
                    place_loc, TimePredictor.DEFAULT_PLACE_TIME)
            return

        self._send_reply(f'{step.description}...')

        start_time = time.time()
        success = False

        # 尝试双杯放置
        if getattr(self.serve, '_dual_mode', False) and hasattr(self.serve, 'place_cup_dual'):
            try:
                success = self.serve.place_cup_dual()
            except Exception as e:
                print(f'  [警告] 双杯放置异常: {e}, 回退到单杯')
                success = False

        # 双杯失败或不需要双杯, 回退到单杯
        if not success:
            try:
                success = self.serve.place_cup()
            except Exception as e:
                print(f'  [警告] 单杯放置异常: {e}')
                success = False

        time.sleep(1)

        place_duration = time.time() - start_time
        if self.planner.time_predictor:
            place_loc = 'table'
            if hasattr(step, 'target') and step.target:
                place_loc = step.target
            # 过滤异常数据: 成功且耗时在合理范围内 (5~120s)
            if success and 5.0 < place_duration < 120.0:
                self.planner.time_predictor.record_place(place_loc, place_duration)
                print(f'  [时间采集] 放置耗时: {place_duration:.1f}s ✓')
            else:
                reason = '未成功' if not success else '耗时异常(>120s, 可能超时)'
                print(f'  [时间采集] 放置耗时: {place_duration:.1f}s ({reason}, 不记录)')

    def _nearest_location(self, x: float, y: float) -> str:
        """找到距离 (x,y) 最近的位置名称。"""
        best_name = 'home'
        best_dist = float('inf')
        for name, loc in self.scene.locations.items():
            d = math.sqrt((loc.x - x) ** 2 + (loc.y - y) ** 2)
            if d < best_dist:
                best_dist = d
                best_name = name
        print(f'  [定位] 当前坐标({x:.2f}, {y:.2f}) -> 最近位置: {best_name} (距离{best_dist:.2f}m)')
        return best_name

    # -------------------------------------------------------------- #
    #  资源清理
    # -------------------------------------------------------------- #

    def cleanup(self):
        if self.rc:
            self.rc.destroy_node()
        if self.obstacle_detector:
            self.obstacle_detector.shutdown()
        if self.serve:
            self.serve.shutdown()
        if self.nav:
            self.nav.shutdown()

# ------------------------------------------------------------------ #
#  训练模式
# ------------------------------------------------------------------ #

def run_training(args):
    """离线训练 RL 智能体。"""
    if not HAS_TORCH:
        print('错误: 需要安装 PyTorch 才能训练')
        return

    print('\n' + '=' * 60)
    print('  RL 智能体训练模式')
    print('=' * 60)

    scene = SceneModel(points_file=POINTS_FILE)
    scene.build_graph()

    env = CafeRLEnv(scene_model=scene, max_steps=60)
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )

    train(env, agent,
          episodes=args.episodes,
          max_tasks_per_episode=args.max_tasks,
          save_path=MODEL_PATH)

    print(f'\n训练完成! 模型保存在: {MODEL_PATH}')


# ------------------------------------------------------------------ #
#  评估模式
# ------------------------------------------------------------------ #

def run_evaluation(args):
    """评估 RL 智能体。"""
    if not HAS_TORCH:
        print('错误: 需要安装 PyTorch 才能评估')
        return

    print('\n' + '=' * 60)
    print('  RL 智能体评估模式')
    print('=' * 60)

    scene = SceneModel(points_file=POINTS_FILE)
    scene.build_graph()
    scene.print_cost_matrix()

    env = CafeRLEnv(scene_model=scene, max_steps=60)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim)
    agent.load_model(MODEL_PATH)
    agent.epsilon = 0.0

    planner = TaskPlanner(scene_model=scene, rl_agent=agent)

    # 生成测试任务
    test_tasks_list = [
        [DeliveryTask(task_id=0, cup_type='ice', target_table=3)],
        [DeliveryTask(task_id=0, cup_type='hot', target_table=1),
         DeliveryTask(task_id=1, cup_type='ice', target_table=5)],
        [DeliveryTask(task_id=0, cup_type='hot', target_table=2),
         DeliveryTask(task_id=1, cup_type='ice', target_table=4),
         DeliveryTask(task_id=2, cup_type='hot', target_table=6)],
    ]

    for i, tasks in enumerate(test_tasks_list):
        print(f'\n--- 测试场景 {i + 1}: {len(tasks)} 个任务 ---')
        for t in tasks:
            cup_name = '热咖啡' if t.cup_type == 'hot' else '冰咖啡'
            print(f'  任务{t.task_id}: {cup_name} → {t.target_name}')

        # 对比策略
        planner.compare_strategies(tasks, 'home')


# ------------------------------------------------------------------ #
#  仿真模式 (不连接实际机器人)
# ------------------------------------------------------------------ #

def run_sim(args):
    """仿真模式: 测试完整流程但不连接实际机器人。"""
    print('\n' + '=' * 60)
    print('  仿真模式 (不连接实际机器人)')
    print('=' * 60)

    # 直接创建场景模型和任务规划器，不创建 RLAgentBot
    scene = SceneModel(points_file=POINTS_FILE)
    scene.load_records(RECORDS_PATH)
    scene.build_graph()

    rl_agent = None
    if HAS_TORCH:
        env_tmp = CafeRLEnv(scene_model=scene)
        rl_agent = DQNAgent(
            state_dim=env_tmp.state_dim,
            action_dim=env_tmp.action_dim,
        )
        if os.path.exists(MODEL_PATH):
            rl_agent.load_model(MODEL_PATH)

    planner = TaskPlanner(
        scene_model=scene,
        rl_agent=rl_agent,
    )

    # ── 测试1: LLM 任务分解 ──
    print('\n' + '=' * 40)
    print('  测试1: LLM 任务分解')
    print('=' * 40)

    test_inputs = [
        '3号桌来杯冰咖啡',
        '5号桌要热咖啡，2号桌来杯冰的',
        '给1号桌和4号桌都送热咖啡',
    ]

    if Chat is None:
        print('   [跳过] 未加载 rabo_dev_kit, 无法测试 LLM 任务分解')
        llm = None
    else:
        llm = Chat(system_prompt=SYSTEM_PROMPT)

    if llm:
        for user_input in test_inputs:
            print(f'\n用户输入: "{user_input}"')
            messages = [{"role": "user", "content": user_input}]
            try:
                response = llm.chat(messages, session_id='sim_test')
                result = parse_llm_response(response)
                tasks, reply, _ = planner.decompose_with_llm(
                    user_input,
                    llm_chat_func=lambda msgs: llm.chat(msgs, session_id='sim_test'),
                )
                print(f'  LLM 回复: {reply}')
                print(f'  解析任务: {[(t.cup_type, t.target_name) for t in tasks]}')
            except Exception as e:
                print(f'  LLM 调用失败: {e}')
                # 回退到规则解析
                tasks, reply, _ = planner.decompose_with_llm(user_input)
                print(f'  规则解析: {reply}')
                print(f'  解析任务: {[(t.cup_type, t.target_name) for t in tasks]}')

    # ── 测试2: RL 调度 ──
    print('\n' + '=' * 40)
    print('  测试2: RL 调度策略对比')
    print('=' * 40)

    test_tasks = [
        DeliveryTask(task_id=0, cup_type='ice', target_table=3),
        DeliveryTask(task_id=1, cup_type='hot', target_table=5),
    ]

    print('\n模拟任务:')
    for t in test_tasks:
        cup_name = '热咖啡' if t.cup_type == 'hot' else '冰咖啡'
        print(f'  任务{t.task_id}: {cup_name} → {t.target_name}')

    # 生成执行计划
    plan = planner.schedule_with_rl(test_tasks, 'home')
    print(f'\n执行计划 (策略: {plan.strategy}):')
    for step in plan.steps:
        print(f'  Step {step.step_id}: {step.description} '
              f'(代价={step.estimated_cost:.2f})')
    print(f'  总预估代价: {plan.total_cost:.2f}')

    # 对比
    planner.compare_strategies(test_tasks, 'home')

    # 打印场景信息
    scene.print_cost_matrix()


# ------------------------------------------------------------------ #
#  完整模式 (聊天交互 + RL调度 + 实际执行)
# ------------------------------------------------------------------ #

def run_full(args):
    """完整模式: 聊天交互 + RL调度 + 实际机器人执行。"""
    print('\n' + '=' * 60)
    print('  单智能体配送系统 (完整模式)')
    print('=' * 60)

    # 初始化 ROS2
    rclpy.init()

    bot = RLAgentBot(
        points_file=POINTS_FILE,
        model_path=MODEL_PATH,
        records_path=RECORDS_PATH,
        enable_chat=True,
    )

    nav = None
    serve = None

    try:
        # 1. 启动聊天交互 (ROS2 executor 旋转让 RemoteControl 能接收消息)
        executor = SingleThreadedExecutor()
        executor.add_node(bot.rc)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()

        time.sleep(3)
        bot.send_greeting()

        # 2. 后台初始化导航
        nav_ready = threading.Event()

        def _init_nav():
            nonlocal nav
            print('[后台] 正在初始化导航...')
            nav = Navigator(
                robot_id=Config.CHASSIS_ROBOT_ID,
                laser_topic=Config.LASER_SCAN_TOPIC,
                map_path=MAP_PATH,
                mode=Config.CHASSIS_MODE,
            )
            bot.nav = nav
            print('[后台] 导航就绪!')
            nav_ready.set()

        threading.Thread(target=_init_nav, daemon=True).start()

        # 3. 等待用户确认任务
        tasks = bot.wait_for_tasks()
        if not tasks:
            print('\n超时，未收到确认。')
            return

        # 3.5 等待导航初始化完成 (必须等, 否则机器人不会移动!)
        if not nav_ready.is_set():
            print('[后台] 等待导航初始化完成...')
            nav_ready.wait(timeout=120)
            if not nav_ready.is_set():
                print('[后台] 导航初始化超时, 退出')
                return

        # 4. 确定杯子类型 (取第一个任务的类型初始化 Serve)
        cup_type = tasks[0].cup_type
        cup_name = '热咖啡' if cup_type == 'hot' else '冰咖啡'

        bot._send_reply('收到，系统正在准备中，请稍候...')
        print(f'[后台] 正在初始化机械臂（{cup_name}模式）...')

        serve = Serve(
            torso_id=Config.TORSO_ID,
            left_arm_id=Config.LEFT_ARM_ID,
            right_arm_id=Config.RIGHT_ARM_ID,
            left_gripper_id=Config.LEFT_GRIPPER_ID,
            right_gripper_id=Config.RIGHT_GRIPPER_ID,
            left_cam_topic=Config.LEFT_CAM_TOPIC,
            right_cam_topic=Config.RIGHT_CAM_TOPIC,
            mode='sim',
            cup_type=cup_type,
        )
        bot.serve = serve
        print('[后台] 机械臂就绪!')

        nav_ready.wait()

        # 5. 初始化障碍物检测器 (尝试激光雷达订阅)
        if bot.obstacle_detector:
            laser_ok = bot.obstacle_detector.try_init_laser()
            if laser_ok:
                print('[后台] 障碍物检测器(激光雷达)已就绪')
            else:
                print('[后台] 障碍物检测器使用耗时推断模式 (无激光雷达)')

        # 6. RL 调度 + 执行
        bot.execute_with_rl(tasks)

    except KeyboardInterrupt:
        print('\n[INFO] 中断')
    except Exception as e:
        print(f'[ERROR] {e}')
        import traceback
        traceback.print_exc()
    finally:
        bot.cleanup()
        rclpy.shutdown()


# ------------------------------------------------------------------ #
#  时间校准模式 (启动仿真收集真实耗时数据)
# ------------------------------------------------------------------ #

def run_calibrate(args):
    """
    时间校准模式: 通过执行完整的配送任务收集真实耗时。

    核心思路:
        不是单独测导航/抓取/放置, 而是让机器人跑一轮完整的配送流程,
        在每一步自动记录真实耗时, 这样:
        1. 吧台上有杯子时才会抓取 (仿真环境自动生成)
        2. 抓取成功后才会放置
        3. 导航/抓取/放置的耗时都会被记录

    流程:
        1. 启动仿真环境 + 聊天交互
        2. 用户发送配送指令 (如 "2号桌冰咖啡")
        3. 机器人执行完整配送: 导航→抓取→导航→放置→返回
        4. 每步耗时自动记录到 TimePredictor
        5. 完成后保存 time_history.json
    """
    print('\n' + '=' * 60)
    print('  时间校准模式: 通过完整配送收集真实耗时')
    print('=' * 60)
    print()
    print('  说明:')
    print('    此模式与 --mode full 相同, 但会在执行后额外:')
    print('    1. 打印每步的真实耗时 (导航/抓取/放置)')
    print('    2. 对比先验估计 vs 校准后参数')
    print('    3. 保存 time_history.json 供后续实验使用')
    print()
    print('  操作步骤:')
    print('    1. 在聊天窗口输入: "2号桌冰咖啡"')
    print('    2. 确认后机器人执行配送')
    print('    3. 可以多次发送不同指令收集更多数据')
    print('    4. 按 Ctrl+C 结束, 自动保存校准数据')
    print()

    # 初始化 ROS2
    rclpy.init()

    bot = RLAgentBot(
        points_file=POINTS_FILE,
        model_path=MODEL_PATH,
        records_path=RECORDS_PATH,
        enable_chat=True,
    )

    nav = None
    serve = None

    try:
        # 1. 启动聊天交互
        executor = SingleThreadedExecutor()
        executor.add_node(bot.rc)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()

        time.sleep(3)
        bot.send_greeting()
        bot._send_reply('⏱ 时间校准模式: 请发送配送指令, 我会记录每步真实耗时。')

        # 2. 后台初始化导航
        print('[校准] 正在初始化导航...')
        nav_ready = threading.Event()

        def _init_nav():
            nonlocal nav
            nav = Navigator(
                robot_id=Config.CHASSIS_ROBOT_ID,
                laser_topic=Config.LASER_SCAN_TOPIC,
                map_path=MAP_PATH,
                mode=Config.CHASSIS_MODE,
            )
            bot.nav = nav
            print('[校准] 导航就绪!')
            nav_ready.set()

        threading.Thread(target=_init_nav, daemon=True).start()

        # 3. 等待用户确认任务
        tasks = bot.wait_for_tasks()
        if not tasks:
            print('\n超时，未收到确认。')
            return

        # 4. 等待导航初始化完成 (必须等, 否则机器人不会移动!)
        if not nav_ready.is_set():
            print('[校准] 等待导航初始化完成...')
            nav_ready.wait(timeout=120)
            if not nav_ready.is_set():
                print('[校准] 导航初始化超时, 退出')
                return

        # 4. 初始化机械臂
        cup_type = tasks[0].cup_type
        cup_name = '热咖啡' if cup_type == 'hot' else '冰咖啡'

        bot._send_reply('收到，系统正在准备中，请稍候...')
        print(f'[校准] 正在初始化机械臂（{cup_name}模式）...')

        serve = Serve(
            torso_id=Config.TORSO_ID,
            left_arm_id=Config.LEFT_ARM_ID,
            right_arm_id=Config.RIGHT_ARM_ID,
            left_gripper_id=Config.LEFT_GRIPPER_ID,
            right_gripper_id=Config.RIGHT_GRIPPER_ID,
            left_cam_topic=Config.LEFT_CAM_TOPIC,
            right_cam_topic=Config.RIGHT_CAM_TOPIC,
            mode='sim',
            cup_type=cup_type,
        )
        bot.serve = serve
        print('[校准] 机械臂就绪!')

        # 5. 初始化障碍物检测器
        if bot.obstacle_detector:
            bot.obstacle_detector.try_init_laser()

        # 6. 执行配送 (与 full 模式相同, 但会自动记录时间)
        bot.execute_with_rl(tasks)

        # 6. 打印校准结果
        if bot.planner.time_predictor:
            stats = bot.planner.time_predictor._stats
            print(f'\n{"=" * 60}')
            print(f'  校准结果对比:')
            print(f'{"=" * 60}')
            print(f'  {"参数":<15s} {"先验估计":<15s} {"校准后":<15s} {"数据量"}')
            print(f'  {"-" * 60}')

            # 导航速度
            nav_keys = [k for k in stats if k.startswith('navigate:') and k != 'navigate:*']
            if nav_keys:
                nav_records = [stats[k] for k in nav_keys if stats[k].count > 0]
                if nav_records:
                    total_count = sum(s.count for s in nav_records)
                    # 从 records 中计算真实速度 (距离/耗时)
                    all_records = (bot.planner.time_predictor._all_records
                                   if bot.planner.time_predictor else [])
                    total_dist = sum(
                        r.distance for r in all_records
                        if r.action == 'navigate')
                    total_time = sum(s.mean * s.count for s in nav_records)
                    avg_speed = total_dist / max(total_time, 0.01) if total_time > 0 else 0
                    prior_speed = TimePredictor.DEFAULT_NAV_SPEED
                    print(f'  {"导航速度(m/s)":<15s} {prior_speed:<15.2f} {avg_speed:<15.4f} {total_count}次')

            # 抓取耗时
            grab_keys = [k for k in stats if k.startswith('grab:')]
            if grab_keys:
                grab_records = [stats[k] for k in grab_keys if stats[k].count > 0]
                if grab_records:
                    total_count = sum(s.count for s in grab_records)
                    avg_grab = sum(s.mean * s.count for s in grab_records) / max(total_count, 1)
                    prior_grab = TimePredictor.DEFAULT_GRAB_TIME
                    print(f'  {"抓取耗时(s)":<15s} {prior_grab:<15.1f} {avg_grab:<15.1f} {total_count}次')

            # 放置耗时
            place_keys = [k for k in stats if k.startswith('place:')]
            if place_keys:
                place_records = [stats[k] for k in place_keys if stats[k].count > 0]
                if place_records:
                    total_count = sum(s.count for s in place_records)
                    avg_place = sum(s.mean * s.count for s in place_records) / max(total_count, 1)
                    prior_place = TimePredictor.DEFAULT_PLACE_TIME
                    print(f'  {"放置耗时(s)":<15s} {prior_place:<15.1f} {avg_place:<15.1f} {total_count}次')

            if not nav_keys and not grab_keys and not place_keys:
                print('  (无校准数据 - 请确保机器人完成了完整的配送流程)')

        print(f'\n[校准] 完成! 后续实验将自动加载校准后的时间参数。')

    except KeyboardInterrupt:
        print('\n[校准] 用户中断, 保存已有数据...')
    except Exception as e:
        print(f'[ERROR] {e}')
        import traceback
        traceback.print_exc()
    finally:
        # 保存校准数据
        if bot.planner.time_predictor:
            history_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'time_history.json')
            bot.planner.time_predictor.save_history(history_path)
            print(f'[时间预测] 校准数据已保存到 {history_path}')

        bot.cleanup()
        rclpy.shutdown()


# ------------------------------------------------------------------ #
#  主入口
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description='单智能体咖啡配送系统 (数据采集 + 场景理解 + 任务规划 + RL执行)')
    parser.add_argument('--mode', default='full',
                        choices=['train', 'eval', 'sim', 'full', 'calibrate'],
                        help='运行模式: train=训练, eval=评估, sim=仿真, full=完整, calibrate=时间校准')
    parser.add_argument('--episodes', type=int, default=5000,
                        help='训练回合数')
    parser.add_argument('--max-tasks', type=int, default=5,
                        help='每回合最大任务数')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='学习率')
    parser.add_argument('--hidden-dim', type=int, default=256,
                        help='隐藏层维度')
    args = parser.parse_args()

    if args.mode == 'train':
        run_training(args)
    elif args.mode == 'eval':
        run_evaluation(args)
    elif args.mode == 'sim':
        run_sim(args)
    elif args.mode == 'full':
        run_full(args)
    elif args.mode == 'calibrate':
        run_calibrate(args)


if __name__ == '__main__':
    main()
