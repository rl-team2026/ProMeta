"""
demo_place_cup.py - 放置咖啡杯

流程:
    1. 机械臂伸出到放置位置（关节角度预设）
    2. 躯干下降 0.2m（将杯子放到桌面）
    3. 夹爪张开释放杯子
    4. 躯干回到 home 位置
    5. 机械臂回到 home 位置

用法:
    python demo_place_cup.py              # 默认左臂
    python demo_place_cup.py --right      # 使用右臂
"""

import sys
import os
import time
import argparse

import rclpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config

# ------------------------------------------------------------------ #
#  放置位置 - 关节角度预设
# ------------------------------------------------------------------ #
# 左臂伸出放置姿态 (第4关节 -1.45 让手臂更伸出)
LEFT_PLACE_JOINTS = [-0.33, 2.55, -1.20, -1.45, 0.33, 0.00]
# 右臂伸出放置姿态（镜像）
RIGHT_PLACE_JOINTS = [0.33, 2.55, -1.20, -1.45, 0.33, 0.00]

# 躯干下降距离 (m)
TORSO_DROP = 0.28

# 手臂收回安全位置 (笛卡尔坐标)
LEFT_RETRACT_POS = (0.2, -0.34, 0.25)
RIGHT_RETRACT_POS = (0.2, 0.34, 0.25)

# 机械臂末端姿态
GRASP_ROLL = 0.0
GRASP_PITCH = 0.0
GRASP_YAW = 0.0


def place_cup(use_left=True):
    """
    执行放置咖啡杯动作。

    Args:
        use_left: True=左臂, False=右臂
    """
    from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper, GalaxeaR1LiteTorso

    side = '左' if use_left else '右'
    print(f'[INFO] 使用{side}臂放置咖啡杯')

    # 初始化硬件
    if use_left:
        arm = GalaxeaA1X(robot_id=Config.LEFT_ARM_ID, mode='sim')
        gripper = GalaxeaG1Gripper(robot_id=Config.LEFT_GRIPPER_ID, mode='sim')
    else:
        arm = GalaxeaA1X(robot_id=Config.RIGHT_ARM_ID, mode='sim')
        gripper = GalaxeaG1Gripper(robot_id=Config.RIGHT_GRIPPER_ID, mode='sim')

    torso = GalaxeaR1LiteTorso(robot_id=Config.TORSO_ID, mode='sim')

    try:
        # Step 1: 机械臂伸出到放置位置
        joints = LEFT_PLACE_JOINTS if use_left else RIGHT_PLACE_JOINTS
        print(f'[1/5] {side}臂伸出到放置位置...')
        arm.move_joints(joints)
        time.sleep(2.0)  # 增加等待, 防止运动超时

        # Step 2: 躯干下降，将杯子放到桌面
        print(f'[2/5] 躯干下降 {TORSO_DROP}m...')
        current_height = torso.get_height()
        torso.set_height(current_height - TORSO_DROP)
        time.sleep(2.0)

        # Step 3: 夹爪张开，释放杯子 (显式最大开度)
        print(f'[3/5] 夹爪张开，释放杯子...')
        gripper.set_position(1.0)
        time.sleep(1.0)

        # Step 4: 躯干回到原始高度
        print(f'[4/5] 躯干复位...')
        torso.set_height(current_height)
        time.sleep(2.0)

        # Step 5: 夹爪闭合，机械臂完全复位
        print(f'[5/5] 夹爪闭合，{side}臂完全复位...')
        gripper.set_position(0.5)
        time.sleep(1.5)
        arm.home()
        time.sleep(2.0)
        # 显式笛卡尔收回，确保完全复位
        retract_pos = LEFT_RETRACT_POS if use_left else RIGHT_RETRACT_POS
        arm.move_to(*retract_pos, GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
        time.sleep(2.0)

        print(f'[OK] 放置完成!')
        return True

    except Exception as e:
        print(f'[ERROR] 放置失败: {e}')
        return False

    finally:
        arm.shutdown()
        gripper.shutdown()
        torso.shutdown()


def main():
    parser = argparse.ArgumentParser(description='放置咖啡杯')
    parser.add_argument('--right', action='store_true', help='使用右臂（默认左臂）')
    args = parser.parse_args()

    rclpy.init()
    try:
        place_cup(use_left=not args.right)
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
