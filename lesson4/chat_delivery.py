"""
chat_delivery.py
咖啡送餐聊天机器人 — 聊天确认桌号 + 咖啡类型 + 完整配送流程。

流程:
    1. 通过遥控器聊天控件询问用户送到几号桌、要热咖啡还是冰咖啡
    2. LLM 提取桌号和咖啡类型，用户确认
    3. 导航到吧台 → 抓取对应杯子
    4. 导航到目标桌 → 放下杯子
    5. 导航回起始位置
    6. 通知用户配送完成

控件配置:
    remote_id: ccc183c575fbcb30978bd2972a8640c53
    chat 控件 id: d99ab52359014b409d1ef5394d126b29

使用:
    python chat_delivery.py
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

# 导航能力 (lesson1)
sys.path.insert(0, os.path.join(ROOT_DIR, 'lesson1'))
from navigator import Navigator

# 抓取/放置能力 (lesson3)
sys.path.insert(0, os.path.join(ROOT_DIR, 'lesson3'))
from serve import Serve

from rabo_dev_kit import Chat, RemoteControl

# ─── 配置 ───
REMOTE_ID = 'ccc183c575fbcb30978bd2972a8640c53'
CHAT_WIDGET_ID = 'd99ab52359014b409d1ef5394d126b29'
POINTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'points.txt')
MAP_PATH = os.path.join(ROOT_DIR, 'lesson1', 'maps', 'map.yaml')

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
你是一个咖啡厅服务机器人的对话助手。你的任务是从用户的回答中提取两个信息：
1. 桌号（1-6）
2. 咖啡类型（热咖啡 hot 或 冰咖啡 ice）

咖啡厅有 6 张桌子，编号 1 到 6。提供热咖啡和冰咖啡两种选择。

规则:
- 用户的回答可能非常口语化，比如"3号桌来杯冰的"、"热咖啡送到2桌"
- 你需要同时提取桌号和咖啡类型
- 如果两个信息都能确定，回复: {"table": 桌号数字, "cup_type": "hot"或"ice", "reply": "回复文本"}
- 如果只确定了其中一个，缺失的字段填 null，追问缺失的信息
- 如果都无法确定，两个字段都填 null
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
        self.confirmed_cup_type = None
        self._waiting_confirm = False
        self._pending_table = None
        self._pending_cup_type = None
        self._done = threading.Event()
        self._greeted = False

    def send_greeting(self):
        if self._greeted:
            return
        self._greeted = True
        greeting = '您好！请问您想要热咖啡还是冰咖啡？送到几号桌呢？（1-6号桌）'
        self._send_reply(greeting)
        self.messages.append({"role": "assistant", "content": json.dumps(
            {"table": None, "cup_type": None, "reply": greeting}, ensure_ascii=False)})

    def _send_reply(self, text):
        self.rc.send(CHAT_WIDGET_ID, text)
        print(f'机器人: {text}')

    def _on_remote_data(self, data):
        chat_data = data.get(CHAT_WIDGET_ID)
        if not chat_data:
            return
        user_input = chat_data.get('value', '').strip()
        if not user_input:
            return

        print(f'用户: {user_input}')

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
        cup_type = result.get("cup_type")

        # 暂存已提取到的信息
        if table is not None:
            self._pending_table = int(table)
        if cup_type is not None:
            self._pending_cup_type = cup_type

        # 两个信息都齐了，进入确认
        if self._pending_table is not None and self._pending_cup_type is not None:
            table_key = f'table{self._pending_table}'
            if table_key not in self.points:
                self._send_reply(f'抱歉，没有 {self._pending_table} 号桌，我们只有 1-6 号桌，请重新告诉我。')
                self._pending_table = None
                return

            cup_name = '热咖啡' if self._pending_cup_type == 'hot' else '冰咖啡'
            self._waiting_confirm = True
            self._send_reply(
                f'好的，我确认一下——您要一杯{cup_name}，送到 {self._pending_table} 号桌，对吗？')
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
            self._send_reply('好的，那请您重新告诉我要什么咖啡、送到几号桌呢？')
            self._pending_table = None
            self._pending_cup_type = None
        else:
            self.confirmed_table = self._pending_table
            self.confirmed_cup_type = self._pending_cup_type
            cup_name = '热咖啡' if self.confirmed_cup_type == 'hot' else '冰咖啡'
            self._send_reply(f'收到！马上为您将{cup_name}送到 {self.confirmed_table} 号桌！')
            self._done.set()

    def wait_for_table(self, timeout=1800):
        self._done.wait(timeout=timeout)
        return self.confirmed_table

    def deliver(self):
        """执行完整配送流程。"""
        table_key = f'table{self.confirmed_table}'
        bar_pos = self.points['bar']
        table_pos = self.points[table_key]
        cup_name = '热咖啡' if self.confirmed_cup_type == 'hot' else '冰咖啡'

        # 记录起始位置
        start_pose = self.nav.get_pose()

        # 1. 导航到吧台
        self._send_reply(f'正在前往吧台取{cup_name}...')
        print('\n[Step 1] 导航到吧台')
        self.nav.nav_to(*bar_pos)

        # 2. 抓取杯子
        self._send_reply(f'到达吧台，正在取{cup_name}...')
        print(f'[Step 2] 抓取{cup_name}')
        self.serve.take_cup()
        time.sleep(1)

        # 3. 导航到目标桌
        self._send_reply(f'{cup_name}已取到，正在送往 {self.confirmed_table} 号桌...')
        print(f'[Step 3] 导航到 {self.confirmed_table} 号桌')
        self.nav.nav_to(*table_pos)

        # 4. 放下杯子
        self._send_reply(f'到达 {self.confirmed_table} 号桌，正在放下{cup_name}...')
        print('[Step 4] 放下杯子')
        self.serve.place_cup()
        time.sleep(1)

        # 5. 返回起始位置
        self._send_reply(f'{cup_name}已送到 {self.confirmed_table} 号桌，请慢用～')
        print('[Step 5] 返回起始位置')
        if start_pose[0] is not None:
            self.nav.nav_to(*start_pose)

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

        # 2. 后台先初始化导航（不依赖杯子类型）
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

        # 3. 等待用户确认桌号和咖啡类型
        table = bot.wait_for_table()
        if table is None:
            print('\n超时，未收到确认。')
            return

        cup_type = bot.confirmed_cup_type
        cup_name = '热咖啡' if cup_type == 'hot' else '冰咖啡'

        # 4. 用户确认后，初始化 Serve（需要知道 cup_type 来加载对应模型）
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

        # 等待导航也就绪
        nav_ready.wait()

        bot._send_reply(f'准备就绪，马上为您将{cup_name}送到 {table} 号桌！')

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
