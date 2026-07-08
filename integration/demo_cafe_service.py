#!/usr/bin/env python3
"""
cafe_service_demo.py — 咖啡配送全流程演示

流程:
    1. 导航到吧台 (2.55, -3.0)
    2. 视觉识别并抓取杯子
    3. 导航到顾客桌 (-0.48, -5.8)
    4. 放下杯子
    5. 导航到待命位置 (5.0, -7.0)

用法:
    python cafe_service_demo.py
"""

import os
import sys
import math
import time

import rclpy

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

# ─── 目标位置 ───
BAR_POS = (2.55, -3.0, math.radians(0))        # 吧台取杯
TABLE_POS = (-0.48, -5.8, math.radians(0))    # 顾客桌
HOME_POS = (5.0, -7.0, math.radians(180))       # 待命位置

MAP_PATH = os.path.join(ROOT_DIR, 'navigation', 'maps', 'map.yaml')


def main():
    nav = None
    serve = None

    try:
        # 初始化导航
        nav = Navigator(
            robot_id=Config.CHASSIS_ROBOT_ID,
            laser_topic=Config.LASER_SCAN_TOPIC,
            map_path=MAP_PATH,
            mode=Config.CHASSIS_MODE,
        )

        # 初始化抓取/放置
        serve = Serve(
            torso_id=Config.TORSO_ID,
            left_arm_id=Config.LEFT_ARM_ID,
            right_arm_id=Config.RIGHT_ARM_ID,
            left_gripper_id=Config.LEFT_GRIPPER_ID,
            right_gripper_id=Config.RIGHT_GRIPPER_ID,
            left_cam_topic=Config.LEFT_CAM_TOPIC,
            right_cam_topic=Config.RIGHT_CAM_TOPIC,
            mode='sim',
            cup_type='ice',
        )

        # Step 1: 导航到吧台
        print('\n' + '=' * 50)
        print('  Step 1: 导航到吧台')
        print('=' * 50)
        if not nav.nav_to(*BAR_POS):
            print('[WARN] 导航到吧台失败，继续尝试抓取...')

        # Step 2: 抓取杯子
        print('\n' + '=' * 50)
        print('  Step 2: 抓取杯子')
        print('=' * 50)
        if not serve.take_cup():
            print('[ERROR] 抓取杯子失败!')
            return

        time.sleep(1)

        # Step 3: 导航到顾客桌
        print('\n' + '=' * 50)
        print('  Step 3: 导航到顾客桌')
        print('=' * 50)
        if not nav.nav_to(*TABLE_POS):
            print('[WARN] 导航到顾客桌失败，继续尝试放置...')

        # Step 4: 放下杯子
        print('\n' + '=' * 50)
        print('  Step 4: 放下杯子')
        print('=' * 50)
        if not serve.place_cup():
            print('[ERROR] 放置杯子失败!')

        time.sleep(1)

        # Step 5: 返回待命位置
        print('\n' + '=' * 50)
        print('  Step 5: 返回待命位置')
        print('=' * 50)
        nav.nav_to(*HOME_POS)

        print('\n[OK] 咖啡配送完成!')

    except KeyboardInterrupt:
        print('\n[INFO] 中断')
    except Exception as e:
        print(f'[ERROR] {e}')
    finally:
        if serve:
            serve.shutdown()
        if nav:
            nav.shutdown()


if __name__ == '__main__':
    main()
