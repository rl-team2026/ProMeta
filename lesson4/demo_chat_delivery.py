"""
demo_chat_delivery.py
咖啡送餐聊天机器人 — 聊天确认桌号 + 完整配送流程。

流程:
    1. 通过遥控器聊天控件询问用户送到几号桌
    2. LLM 提取桌号，用户确认
    3. 导航到吧台 → 抓取杯子
    4. 导航到目标桌 → 放下杯子
    5. 导航回起始位置
    6. 通知用户配送完成

控件配置:
    remote_id: ccc183c575fbcb30978bd2972a8640c53
    chat 控件 id: d99ab52359014b409d1ef5394d126b29

使用:
    python demo_chat_delivery.py
"""

import sys
import os
import json
import math
import time
import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor

# 项目根目录
ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT_DIR)
from config import Config

# 导航能力 (lesson0)
sys.path.insert(0, os.path.join(ROOT_DIR, 'lesson0'))
from navigator import Navigator

# 抓取/放置能力 (lesson3)
sys.path.insert(0, os.path.join(ROOT_DIR, 'lesson3'))
from serve import Serve

from rabo_dev_kit import Chat, RemoteControl

# ─── 配置 ───
REMOTE_ID = 'ccc183c575fbcb30978bd2972a8640c53'
CHAT_WIDGET_ID = 'd99ab52359014b409d1ef5394d126b29'
POINTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'points.txt')
MAP_PATH = os.path.join(ROOT_DIR, 'lesson0', 'maps', 'map.yaml')

SESSION_ID = 'cafe_delivery_001'


# ------------------------------------------------------------------ #
#  加载位置点
# ------------------------------------------------------------------ #

def load_points(path):
    """解析 points.txt，返回 {name: (x, y, yaw_rad)}。"""
    points = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, coords = line.split(':')
            x, y, yaw_deg = coords.split(',')
            points[name.strip()] = (
                float(x), float(y), math.radians(float(yaw_deg))
            )
    return points


# ------------------------------------------------------------------ #
#  LLM 工具
# ------------------------------------------------------------------ #

SYSTEM_PROMPT = """\
你是一个咖啡厅服务机器人的对话助手。你的任务是从用户的回答中提取他们想要送咖啡到的桌号。

咖啡厅有 6 张桌子，编号 1 到 6。

规则:
- 用户的回答可能非常口语化、模糊或个性化，比如"老地方"、"靠窗第二桌"、"上次那个位置"等
- 你需要尽力从用户的话中提取出一个明确的桌号（1-6 的数字）
- 如果你能确定桌号，请用 JSON 格式回复: {"table": 桌号数字, "reply": "你的回复文本"}
- 如果你无法确定桌号，请用 JSON 格式回复: {"table": null, "reply": "你的追问文本"}
- reply 中的文本要自然友好，像真人服务员一样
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
        return {"table": None, "reply": response}


# ------------------------------------------------------------------ #
#  聊天机器人
# ------------------------------------------------------------------ #

class CafeDeliveryBot:
    """咖啡送餐聊天机器人。"""

    def __init__(self, nav, serve, points):
        self.nav = nav
        self.serve = serve
        self.points = points

        self.llm = Chat(system_prompt=SYSTEM_PROMPT)
        self.rc = RemoteControl(
            remote_id=REMOTE_ID,
            callback=self._on_remote_data,
        )
        self.messages = []
        self.confirmed_table = None
        self._waiting_confirm = False
        self._pending_table = None
        self._done = threading.Event()
        self._greeted = False
        self._phase = 'ordering'  # ordering → preparing → delivering → done
        self._idle_timer = None

    def send_greeting(self):
        if self._greeted:
            return
        self._greeted = True
        greeting = '您好！请问您希望把咖啡送到几号桌呢？（1-6号桌）'
        self._send_reply(greeting)
        self.messages.append({"role": "assistant", "content": json.dumps(
            {"table": None, "reply": greeting}, ensure_ascii=False)})
        self._start_idle_timer()

    # -------------------------------------------------------------- #
    #  30 秒闲聊定时器
    # -------------------------------------------------------------- #

    _IDLE_PROMPTS = {
        'ordering': (
            "用户已经 30 秒没说话了，作为咖啡厅服务员，"
            "请主动说一句轻松有趣的话活跃气氛，同时顺便提醒用户告诉你要送到几号桌。"
            "直接输出你要说的话，不要 JSON。"
        ),
        'preparing': (
            "用户已确认了桌号，系统正在准备中，用户在等待。"
            "请主动说一句关于咖啡文化的有趣话题陪用户聊天，"
            "比如咖啡豆产地、烘焙工艺、咖啡厅的特色等，让用户耐心等待。"
            "每次说不同的内容。直接输出你要说的话，不要 JSON。"
        ),
        'delivering': (
            "你正在为顾客配送咖啡，顾客在等待中。"
            "请主动说一句轻松有趣的话陪顾客聊天，"
            "主题围绕咖啡文化、咖啡豆产地、咖啡厅主理人对优质咖啡的品位、"
            "或者今日推荐饮品等。每次说不同的内容，不要重复。"
            "直接输出你要说的话，不要 JSON。"
        ),
    }

    def _start_idle_timer(self):
        """启动/重置 30 秒闲聊定时器。"""
        self._stop_idle_timer()
        if self._phase == 'done':
            return
        self._idle_timer = threading.Timer(30.0, self._idle_chat)
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _stop_idle_timer(self):
        if self._idle_timer:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _idle_chat(self):
        """30 秒无消息，根据当前阶段主动闲聊。"""
        if self._phase == 'done':
            return
        prompt = self._IDLE_PROMPTS.get(self._phase)
        if prompt:
            response = self.llm.chat(
                [{"role": "user", "content": prompt}])
            self._send_reply(response.strip())
        self._start_idle_timer()

    def _send_reply(self, text):
        self.rc.send(CHAT_WIDGET_ID, text)
        print(f'机器人: {text}')
        self._start_idle_timer()

    def _on_remote_data(self, data):
        chat_data = data.get(CHAT_WIDGET_ID)
        if not chat_data:
            return
        user_input = chat_data.get('value', '').strip()
        if not user_input:
            return

        print(f'用户: {user_input}')
        self._start_idle_timer()

        if self._waiting_confirm:
            self._handle_confirm(user_input)
        else:
            self._handle_chat(user_input)

    def _handle_chat(self, user_input):
        self.messages.append({"role": "user", "content": user_input})
        response = self.llm.chat(self.messages, session_id=SESSION_ID)
        result = parse_llm_response(response)

        reply = result.get("reply", response)
        table = result.get("table")

        if table is not None:
            table = int(table)
            table_key = f'table{table}'
            if table_key not in self.points:
                self._send_reply(f'抱歉，没有 {table} 号桌，我们只有 1-6 号桌，请重新告诉我。')
                return

            self._pending_table = table
            self._waiting_confirm = True
            self._send_reply(f'好的，我确认一下——您要把咖啡送到 {table} 号桌，对吗？')
            self.messages.append({"role": "assistant", "content": response})
        else:
            self._send_reply(reply)
            self.messages.append({"role": "assistant", "content": response})

    _CONFIRM_WORDS = {'对', '是', '是的', '好', '好的', '没错', '确认', '嗯', '行',
                       '可以', '对的', 'yes', 'ok', 'y', '确定', '就是', '没问题'}
    _DENY_WORDS = {'不', '不是', '不对', '错', '换', '改', 'no', '不要'}

    def _handle_confirm(self, user_input):
        self._waiting_confirm = False
        text = user_input.strip().lower()

        # 简单关键词匹配，不再依赖 LLM 判断确认
        confirmed = any(w in text for w in self._CONFIRM_WORDS)
        denied = any(w in text for w in self._DENY_WORDS)

        if denied or (not confirmed):
            self._send_reply('好的，那请您再告诉我要送到几号桌呢？')
            self._pending_table = None
        else:
            self.confirmed_table = self._pending_table
            self._phase = 'preparing'
            self._send_reply(f'收到！马上为您将咖啡送到 {self._pending_table} 号桌！')
            self._done.set()

    def wait_for_table(self, timeout=1800):
        self._done.wait(timeout=timeout)
        return self.confirmed_table

    def deliver(self):
        """执行完整配送流程。"""
        self._phase = 'delivering'
        table_key = f'table{self.confirmed_table}'
        bar_pos = self.points['bar']
        table_pos = self.points[table_key]

        # 记录起始位置
        start_pose = self.nav.get_pose()

        # 1. 导航到吧台
        self._send_reply('正在前往吧台取咖啡...')
        print('\n[Step 1] 导航到吧台')
        self.nav.nav_to(*bar_pos)

        # 2. 抓取杯子
        self._send_reply('到达吧台，正在取咖啡...')
        print('[Step 2] 抓取杯子')
        self.serve.take_cup()
        time.sleep(1)

        # 3. 导航到目标桌
        self._send_reply(f'咖啡已取到，正在送往 {self.confirmed_table} 号桌...')
        print(f'[Step 3] 导航到 {self.confirmed_table} 号桌')
        self.nav.nav_to(*table_pos)

        # 4. 放下杯子
        self._send_reply(f'到达 {self.confirmed_table} 号桌，正在放下咖啡...')
        print('[Step 4] 放下杯子')
        self.serve.place_cup()
        time.sleep(1)

        # 5. 返回起始位置
        self._send_reply(f'咖啡已送到 {self.confirmed_table} 号桌，请慢用～')
        print('[Step 5] 返回起始位置')
        if start_pose[0] is not None:
            self.nav.nav_to(*start_pose)

        self._phase = 'done'
        self._stop_idle_timer()
        self._send_reply('服务完成！祝您用餐愉快！')
        print('\n[OK] 配送完成!')


# ------------------------------------------------------------------ #
#  入口
# ------------------------------------------------------------------ #

def main():
    points = load_points(POINTS_FILE)
    print(f'已加载 {len(points)} 个位置点: {", ".join(points.keys())}')

    nav = None
    serve = None
    bot = None

    try:
        # 1. 启动聊天机器人（让用户立刻开始交互）
        rclpy.init()
        bot = CafeDeliveryBot(nav=None, serve=None, points=points)

        executor = SingleThreadedExecutor()
        executor.add_node(bot.rc)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()

        time.sleep(3)
        bot.send_greeting()

        # 2. 异步初始化导航和抓取（聊天同时进行）
        init_ready = threading.Event()

        def _init_services():
            nonlocal nav, serve
            print('[后台] 正在初始化导航和机械臂...')
            nav = Navigator(
                robot_id=Config.CHASSIS_ROBOT_ID,
                laser_topic=Config.LASER_SCAN_TOPIC,
                map_path=MAP_PATH,
                mode=Config.CHASSIS_MODE,
            )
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
            bot.nav = nav
            bot.serve = serve
            print('[后台] 导航和机械臂就绪!')
            init_ready.set()

        init_thread = threading.Thread(target=_init_services, daemon=True)
        init_thread.start()

        # 3. 等待用户确认桌号
        table = bot.wait_for_table()
        if table is None:
            print('\n超时，未收到确认。')
            return

        # 4. 确认桌号后，等待后台初始化完成
        if not init_ready.is_set():
            bot._send_reply('收到，系统正在准备中，请稍候...')
            init_ready.wait()
        bot._send_reply(f'好的，马上为您将咖啡送到 {table} 号桌！')

        # 5. 执行配送
        bot.deliver()

    except KeyboardInterrupt:
        print('\n[INFO] 中断')
    except Exception as e:
        print(f'[ERROR] {e}')
        import traceback
        traceback.print_exc()
    finally:
        if bot:
            bot.rc.destroy_node()
        if serve:
            serve.shutdown()
        if nav:
            nav.shutdown()


if __name__ == '__main__':
    main()
