"""
demo_chat_delivery.py
咖啡送餐聊天机器人 demo（通过 RemoteControl 遥控器交互）。

流程:
    1. 机器人通过遥控器聊天控件主动询问用户希望把咖啡送到几号桌
    2. 用户通过聊天控件回答（如"靠窗那桌"、"3号"等）
    3. 机器人通过 LLM 提取桌号，向用户确认
    4. 用户确认后输出最终桌号

控件配置:
    remote_id: ccc183c575fbcb30978bd2972a8640c53
    chat 控件 id: d99ab52359014b409d1ef5394d126b29

使用:
    python demo_chat_delivery.py
"""

import sys
import os
import json
import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config  # noqa: F401

from rabo_dev_kit import Chat, RemoteControl

# ─── 配置 ───
REMOTE_ID = 'ccc183c575fbcb30978bd2972a8640c53'
CHAT_WIDGET_ID = 'd99ab52359014b409d1ef5394d126b29'

SYSTEM_PROMPT = """\
你是一个咖啡厅服务机器人的对话助手。你的任务是从用户的回答中提取他们想要送咖啡到的桌号。

规则:
- 用户的回答可能非常口语化、模糊或个性化，比如"老地方"、"靠窗第二桌"、"上次那个位置"等
- 你需要尽力从用户的话中提取出一个明确的桌号（数字）
- 如果你能确定桌号，请用 JSON 格式回复: {"table": 桌号数字, "reply": "你的回复文本"}
- 如果你无法确定桌号，请用 JSON 格式回复: {"table": null, "reply": "你的追问文本"}
- reply 中的文本要自然友好，像真人服务员一样
- 只输出 JSON，不要输出其他内容
"""

SESSION_ID = 'cafe_delivery_001'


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


class CafeDeliveryBot:
    """咖啡送餐聊天机器人，通过 RemoteControl 聊天控件交互。"""

    def __init__(self):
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

    def send_greeting(self):
        """WebSocket 连接就绪后发送问候。"""
        if self._greeted:
            return
        self._greeted = True
        greeting = '您好！请问您希望把咖啡送到几号桌呢？'
        self._send_reply(greeting)
        self.messages.append({"role": "assistant", "content": json.dumps(
            {"table": None, "reply": greeting}, ensure_ascii=False)})

    def _send_reply(self, text):
        """向聊天控件发送机器人回复。"""
        self.rc.send(CHAT_WIDGET_ID, text)
        print(f'机器人: {text}')

    def _on_remote_data(self, data):
        """处理遥控器回调数据。"""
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
        """处理用户聊天消息，提取桌号。"""
        self.messages.append({"role": "user", "content": user_input})
        response = self.llm.chat(self.messages, session_id=SESSION_ID)
        result = parse_llm_response(response)

        reply = result.get("reply", response)
        table = result.get("table")

        if table is not None:
            self._pending_table = table
            self._waiting_confirm = True
            confirm_msg = f'好的，我确认一下——您要把咖啡送到 {table} 号桌，对吗？'
            self._send_reply(confirm_msg)
            self.messages.append({"role": "assistant", "content": response})
        else:
            self._send_reply(reply)
            self.messages.append({"role": "assistant", "content": response})

    def _handle_confirm(self, user_input):
        """处理用户对桌号的确认。"""
        self._waiting_confirm = False
        confirm_response = self.llm.chat(
            [{"role": "user", "content":
              f'用户说了"{user_input}"，他是在确认送到{self._pending_table}号桌吗？'
              f'回复 JSON: {{"confirmed": true/false, "reply": "回复文本"}}'}]
        )
        confirm_result = parse_llm_response(confirm_response)

        if confirm_result.get("confirmed", False):
            self.confirmed_table = self._pending_table
            reply = confirm_result.get("reply",
                                       f"收到！马上为您将咖啡送到 {self._pending_table} 号桌！")
            self._send_reply(reply)
            print(f'\n{"=" * 50}')
            print(f'  最终确认: 送咖啡到 {self.confirmed_table} 号桌')
            print(f'{"=" * 50}')
            self._done.set()
        else:
            reply = confirm_result.get("reply", "好的，那请您再告诉我要送到几号桌呢？")
            self._send_reply(reply)
            self._pending_table = None

    def wait_for_result(self, timeout=120):
        """等待用户确认桌号，返回桌号或 None。"""
        self._done.wait(timeout=timeout)
        return self.confirmed_table


def main():
    rclpy.init()

    print('=' * 50)
    print('  咖啡厅送餐机器人 (RemoteControl)')
    print('=' * 50)
    print()

    bot = CafeDeliveryBot()

    try:
        executor = SingleThreadedExecutor()
        executor.add_node(bot.rc)

        # 在后台 spin，等待 WebSocket 连接建立
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()

        # 等待连接就绪后发送问候
        import time
        time.sleep(3)
        bot.send_greeting()

        table = bot.wait_for_result(timeout=1800)
        if table is None:
            print('\n超时，未收到确认。')

    except KeyboardInterrupt:
        print('\n中断')
    finally:
        bot.rc.destroy_node()
        rclpy.shutdown()

    return bot.confirmed_table


if __name__ == '__main__':
    main()
