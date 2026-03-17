"""
demo_chat_delivery.py
咖啡送餐聊天机器人 demo。

流程:
    1. 机器人主动询问用户希望把咖啡送到几号桌
    2. 用户可能用各种个性化方式回答（如"靠窗那桌"、"老位置"、"3号"等）
    3. 机器人通过 LLM 提取桌号，向用户确认
    4. 用户确认后输出最终桌号

使用:
    python demo_chat_delivery.py
"""

import sys
import os
import json

# 导入项目根目录的统一配置（确保 RDTP_USER_SCENE 等环境变量已设置）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config  # noqa: F401

from rabo_dev_kit import Chat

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

SESSION_ID = "cafe_delivery_001"


def parse_llm_response(response: str) -> dict:
    """从 LLM 回复中解析 JSON。"""
    # 尝试直接解析
    text = response.strip()
    # 去除可能的 markdown 代码块标记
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


def main():
    llm = Chat(system_prompt=SYSTEM_PROMPT)

    print('=' * 50)
    print('  咖啡厅送餐机器人')
    print('=' * 50)
    print()

    # 第一轮：机器人主动询问
    greeting = "您好！请问您希望把咖啡送到几号桌呢？"
    print(f'机器人: {greeting}')

    # 对话历史
    messages = [
        {"role": "assistant", "content": json.dumps(
            {"table": None, "reply": greeting}, ensure_ascii=False)},
    ]

    confirmed_table = None

    while confirmed_table is None:
        # 获取用户输入
        user_input = input('\n你: ').strip()
        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'q'):
            print('\n机器人: 好的，再见！')
            break

        # 发送给 LLM
        messages.append({"role": "user", "content": user_input})
        response = llm.chat(messages, session_id=SESSION_ID)
        result = parse_llm_response(response)

        reply = result.get("reply", response)
        table = result.get("table")

        if table is not None:
            # LLM 提取到了桌号，向用户确认
            print(f'\n机器人: 好的，我确认一下——您要把咖啡送到 {table} 号桌，对吗？')
            messages.append({"role": "assistant", "content": response})

            confirm = input('\n你: ').strip()
            messages.append({"role": "user", "content": confirm})

            # 让 LLM 判断用户是否确认
            confirm_response = llm.chat(
                [{"role": "user", "content":
                  f'用户说了"{confirm}"，他是在确认送到{table}号桌吗？'
                  f'回复 JSON: {{"confirmed": true/false, "reply": "回复文本"}}'}]
            )
            confirm_result = parse_llm_response(confirm_response)

            if confirm_result.get("confirmed", False):
                confirmed_table = table
                print(f'\n机器人: {confirm_result.get("reply", f"收到！马上为您将咖啡送到 {table} 号桌！")}')
            else:
                print(f'\n机器人: {confirm_result.get("reply", "好的，那请您再告诉我要送到几号桌呢？")}')
        else:
            # 无法确定桌号，继续追问
            print(f'\n机器人: {reply}')
            messages.append({"role": "assistant", "content": response})

    if confirmed_table is not None:
        print(f'\n{"=" * 50}')
        print(f'  最终确认: 送咖啡到 {confirmed_table} 号桌')
        print(f'{"=" * 50}')

    return confirmed_table


if __name__ == '__main__':
    main()
