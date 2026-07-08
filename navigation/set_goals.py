#!/usr/bin/env python3
"""
目标位置设定脚本
功能：遥控机器人到达目标位置，记录并保存为导航目标点
用法：python3 set_goals.py

按键：W/S/A/D 遥控, R 记录当前位置, L 列出目标, X 删除末尾, Q 保存退出
"""

import os
import sys
import time
import math
import select
import termios
import tty
import yaml

import rclpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis

# ─── 参数 ───
ROBOT_ID = Config.CHASSIS_ROBOT_ID
SCENE_ID = os.environ.get('RDTP_USER_SCENE', None)
LINEAR_SPEED = 0.10
ANGULAR_SPEED = 0.25
GOALS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'config', 'goals.yaml')

HELP_TEXT = """
╔══════════════════════════════════════╗
║      目标位置设定 - 键盘遥控          ║
╠══════════════════════════════════════╣
║  W / S  :  前进 / 后退               ║
║  A / D  :  左转 / 右转               ║
║  Space  :  停止                      ║
║  R      :  记录当前位置为目标点        ║
║  I      :  手动输入目标位置            ║
║  L      :  列出已记录的目标点          ║
║  X      :  删除最后一个目标点          ║
║  Q      :  保存并退出                 ║
╚══════════════════════════════════════╝
"""


class KeyboardReader:
    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)

    def read_key(self, timeout=0.1):
        try:
            tty.setraw(self.fd)
            rlist, _, _ = select.select([sys.stdin], [], [], timeout)
            if rlist:
                return sys.stdin.read(1)
            return None
        finally:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def restore(self):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def read_line(self, prompt=''):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)
        try:
            return input(prompt)
        except EOFError:
            return ''


def get_current_pose(chassis):
    odom = chassis.get_odom_data()
    if not odom:
        return None
    pos = odom['position']
    ori = odom['orientation']
    siny = 2.0 * (ori['w'] * ori['z'] + ori['x'] * ori['y'])
    cosy = 1.0 - 2.0 * (ori['y'] ** 2 + ori['z'] ** 2)
    yaw = math.atan2(siny, cosy)
    return pos['x'], pos['y'], yaw


def load_goals():
    if os.path.exists(GOALS_FILE):
        with open(GOALS_FILE, 'r') as f:
            data = yaml.safe_load(f)
            return data.get('goals', []) if data else []
    return []


def save_goals(goals):
    os.makedirs(os.path.dirname(GOALS_FILE), exist_ok=True)
    with open(GOALS_FILE, 'w') as f:
        yaml.dump({'goals': goals}, f, default_flow_style=False, allow_unicode=True)
    print(f'[OK] 已保存 {len(goals)} 个目标点到 {GOALS_FILE}')


def print_goals(goals):
    if not goals:
        print('\n  (暂无目标点)')
        return
    print(f'\n  === 目标点列表 ({len(goals)} 个) ===')
    for i, g in enumerate(goals):
        print(f'  [{i}] {g["name"]:12s}  '
              f'x={g["x"]:+.3f}  y={g["y"]:+.3f}  '
              f'yaw={math.degrees(g["yaw"]):+.1f}°')
    print()


def print_odom(chassis):
    pose = get_current_pose(chassis)
    if pose:
        x, y, yaw = pose
        print(f'\r  位置: x={x:+.3f} y={y:+.3f} yaw={math.degrees(yaw):+.1f}°  ',
              end='', flush=True)


def main():
    rclpy.init()
    chassis = None
    kb = KeyboardReader()

    try:
        print('[INFO] 连接机器人 ...')
        chassis = GalaxeaR1LiteChassis(robot_id=ROBOT_ID, mode='sim',
                                        scene_id=SCENE_ID)
        print('[OK] 机器人已连接')

        goals = load_goals()
        if goals:
            print(f'[INFO] 已加载 {len(goals)} 个已有目标点')
            print_goals(goals)

        print(HELP_TEXT)
        last_odom_time = 0

        while True:
            key = kb.read_key(timeout=0.1)
            if key:
                key_lower = key.lower()

                if key_lower == 'q':
                    chassis.stop()
                    print('\n')
                    save_goals(goals)
                    break
                elif key_lower == 'w':
                    chassis.drive(LINEAR_SPEED)
                elif key_lower == 's':
                    chassis.drive(-LINEAR_SPEED)
                elif key_lower == 'a':
                    chassis.spin(-ANGULAR_SPEED)
                elif key_lower == 'd':
                    chassis.spin(ANGULAR_SPEED)
                elif key == ' ':
                    chassis.stop()
                elif key_lower == 'r':
                    chassis.stop()
                    time.sleep(0.3)
                    pose = get_current_pose(chassis)
                    if pose:
                        x, y, yaw = pose
                        name = kb.read_line(
                            f'\n  当前位置: x={x:+.3f} y={y:+.3f} yaw={math.degrees(yaw):+.1f}°\n'
                            f'  输入目标名称 (回车使用 goal_{len(goals)}): ')
                        if not name.strip():
                            name = f'goal_{len(goals)}'
                        goals.append({
                            'name': name.strip(),
                            'x': round(x, 4),
                            'y': round(y, 4),
                            'yaw': round(yaw, 4),
                        })
                        print(f'  [OK] 已记录: {name.strip()} ({x:+.3f}, {y:+.3f})')
                    else:
                        print('\n  [WARN] 无法获取当前位置')
                elif key_lower == 'i':
                    chassis.stop()
                    try:
                        x_str = kb.read_line('\n  输入 x 坐标: ')
                        y_str = kb.read_line('  输入 y 坐标: ')
                        yaw_str = kb.read_line('  输入 yaw 角度(度, 回车默认0): ')
                        x = float(x_str)
                        y = float(y_str)
                        yaw_deg = float(yaw_str) if yaw_str.strip() else 0.0
                        yaw = math.radians(yaw_deg)
                        name = kb.read_line(
                            f'  输入目标名称 (回车使用 goal_{len(goals)}): ')
                        if not name.strip():
                            name = f'goal_{len(goals)}'
                        goals.append({
                            'name': name.strip(),
                            'x': round(x, 4),
                            'y': round(y, 4),
                            'yaw': round(yaw, 4),
                        })
                        print(f'  [OK] 已添加: {name.strip()} '
                              f'({x:+.3f}, {y:+.3f}, yaw={yaw_deg:+.1f}°)')
                    except ValueError:
                        print('  [ERROR] 输入无效，请输入数字')
                elif key_lower == 'l':
                    print_goals(goals)
                elif key_lower == 'x':
                    if goals:
                        removed = goals.pop()
                        print(f'\n  [OK] 已删除: {removed["name"]}')
                    else:
                        print('\n  (无目标点可删除)')

            now = time.time()
            if now - last_odom_time > 0.5:
                print_odom(chassis)
                last_odom_time = now

    except KeyboardInterrupt:
        print('\n[INFO] Ctrl+C 退出')
        if goals:
            save_goals(goals)
    finally:
        kb.restore()
        if chassis:
            chassis.stop()
            time.sleep(0.3)
            chassis.shutdown()
        rclpy.shutdown()
        print('[OK] 已清理退出')


if __name__ == '__main__':
    main()
