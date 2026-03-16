"""
demo_grab_cup.py
结合 lesson2 的双目视觉定位和机械臂控制，实现检测并抓取咖啡杯。

坐标系关系（俯视图）:
    - 底盘中心: cup_detector 输出的坐标原点
    - 机械臂原点: 相对底盘中心偏移
      - x 方向偏移: +0.09 m（机械臂原点比底盘中心靠前 0.09m）
      - y 方向偏移: +0.335 m（机械臂在底盘中心的左侧）

    底盘坐标系与机械臂坐标系方向一致:
        +x = 前, -x = 后
        +y = 左, -y = 右
        +z = 上, -z = 下

    转换公式:
        arm_x = cup_x - 0.09    (机械臂比底盘中心靠前 0.09m)
        arm_y = cup_y - 0.335   (机械臂在底盘左侧 0.335m)
        arm_z = cup_z           (高度方向无偏移)

用法:
    # 使用双目相机实时检测（需要 ROS2 环境）
    python demo_grab_cup.py

    # 使用指定的左右图片测试
    python demo_grab_cup.py --left left.png --right right.png

    # 直接指定杯子相对底盘的坐标（跳过视觉检测）
    python demo_grab_cup.py --cup-pos 0.5 -0.1 0.3
"""

import argparse
import sys
import os
import time

# ------------------------------------------------------------------ #
#  坐标偏移配置（底盘中心 → 机械臂原点）                                  #
# ------------------------------------------------------------------ #

ARM_OFFSET_X = 0.09     # 机械臂原点比底盘中心靠前 0.09m
GRIPPER_LENGTH = 0.07   # 夹爪长度补偿（末端到夹持点的距离）
ARM_OFFSET_Y = 0.335    # 机械臂在底盘中心左侧 0.335m
ARM_OFFSET_Z = 0.0      # 高度方向无偏移

# 抓取高度微调（从杯子侧面抓取时的高度偏移）
GRASP_Z_OFFSET = 0.0    # 可根据实际杯子高度调整

# 机械臂预备姿态的 roll, pitch, yaw（根据抓取方向调整）
GRASP_ROLL = 0.0
GRASP_PITCH = 0.0       # 水平抓取
GRASP_YAW = 0.0


def chassis_to_arm(cup_x, cup_y, cup_z):
    """
    将杯子在底盘坐标系中的位置转换为机械臂坐标系。

    参数:
        cup_x, cup_y, cup_z: 杯子相对底盘中心的坐标 (米)

    返回:
        (arm_x, arm_y, arm_z): 机械臂坐标系中的目标位置
    """
    arm_x = cup_x - ARM_OFFSET_X - GRIPPER_LENGTH
    arm_y = cup_y - ARM_OFFSET_Y
    arm_z = cup_z - ARM_OFFSET_Z
    return arm_x, arm_y, arm_z


def detect_cup_from_images(left_path, right_path):
    """从左右目图片检测杯子位置"""
    import cv2
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lesson2'))
    from cup_detector import CupDetector

    detector = CupDetector()

    left_img = cv2.imread(left_path)
    right_img = cv2.imread(right_path)
    if left_img is None or right_img is None:
        print(f'错误: 无法读取图片')
        return None

    result = detector.detect(left_img, right_img)
    if result is None:
        print('未检测到杯子')
        return None

    return result.position


def grab_cup(cup_x, cup_y, cup_z):
    """
    完整的抓取流程:
        1. 计算机械臂目标坐标
        2. 打开夹爪
        3. 移动机械臂到杯子上方（预抓取位置）
        4. 下降到抓取位置
        5. 闭合夹爪
        6. 抬起
        7. 回到初始位置
    """
    from rabo_robocap import GalaxeaA1X, GalaxeaG1Gripper, GalaxeaR1LiteTorso

    # 坐标转换
    arm_x, arm_y, arm_z = chassis_to_arm(cup_x, cup_y, cup_z)
    print(f'\n=== 抓取任务 ===')
    print(f'杯子位置（底盘坐标）: x={cup_x:.3f}, y={cup_y:.3f}, z={cup_z:.3f}')
    print(f'目标位置（机械臂坐标）: x={arm_x:.3f}, y={arm_y:.3f}, z={arm_z:.3f}')

    # 初始化
    print('\n[1/7] 初始化机械臂和夹爪...')
    left_arm = GalaxeaA1X(robot_id='left_arm', mode='sim')
    left_gripper = GalaxeaG1Gripper(robot_id='left_gripper', mode='sim')
    torso = GalaxeaR1LiteTorso(robot_id='r1_torso', mode='sim')

    try:
        # 打开夹爪（1.0=全开）
        print('[2/7] 打开夹爪...')
        left_gripper.set_position(1.0)
        time.sleep(0.5)

        # 移动到预抓取位置（杯子上方）
        pre_grasp_z = arm_z + 0.10  # 上方 10cm
        print(f'[3/7] 移动到预抓取位置: ({arm_x:.3f}, {arm_y:.3f}, {pre_grasp_z:.3f})')
        left_arm.move_to(arm_x, arm_y, pre_grasp_z,
                         GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
        time.sleep(1.0)

        # 下降到抓取位置
        grasp_z = arm_z + GRASP_Z_OFFSET
        print(f'[4/7] 下降到抓取位置: ({arm_x:.3f}, {arm_y:.3f}, {grasp_z:.3f})')
        left_arm.move_to(arm_x, arm_y, grasp_z,
                         GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
        time.sleep(1.0)

        # 半闭合夹爪夹住杯子（0.5=半合）
        print('[5/7] 闭合夹爪，抓取杯子...')
        left_gripper.set_position(0.5)
        time.sleep(1.0)

        # 抬起
        lift_z = arm_z + 0.15  # 抬起 15cm
        print(f'[6/7] 抬起杯子: z={lift_z:.3f}')
        left_arm.move_to(arm_x, arm_y, lift_z,
                         GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
        time.sleep(1.0)

        print('[7/7] 抓取完成！')
        print(f'杯子已抬起到机械臂坐标 ({arm_x:.3f}, {arm_y:.3f}, {lift_z:.3f})')

        # 等待用户确认后复位
        input('\n按 Enter 释放杯子并复位...')

        # 放下杯子
        left_arm.move_to(arm_x, arm_y, grasp_z,
                         GRASP_ROLL, GRASP_PITCH, GRASP_YAW)
        time.sleep(1.0)
        left_gripper.set_position(1.0)
        time.sleep(0.5)

        # 复位
        print('复位中...')
        left_arm.home()
        torso.home()

    finally:
        left_arm.shutdown()
        left_gripper.shutdown()
        torso.shutdown()
        print('已关闭所有组件')


def main():
    parser = argparse.ArgumentParser(description='双目识别 + 机械臂抓取咖啡杯 Demo')
    parser.add_argument('--left', type=str, help='左目图片路径')
    parser.add_argument('--right', type=str, help='右目图片路径')
    parser.add_argument('--cup-pos', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help='直接指定杯子相对底盘中心的坐标 (米)')
    args = parser.parse_args()

    if args.cup_pos:
        # 直接使用指定坐标
        cup_x, cup_y, cup_z = args.cup_pos
        print(f'使用指定坐标: x={cup_x}, y={cup_y}, z={cup_z}')

    elif args.left and args.right:
        # 从图片检测
        print('从图片检测杯子位置...')
        pos = detect_cup_from_images(args.left, args.right)
        if pos is None:
            sys.exit(1)
        cup_x, cup_y, cup_z = pos
        print(f'检测到杯子: x={cup_x:.4f}, y={cup_y:.4f}, z={cup_z:.4f}')

    else:
        parser.print_help()
        print('\n示例:')
        print('  python demo_grab_cup.py --cup-pos 0.5 -0.1 0.3')
        print('  python demo_grab_cup.py --left left.png --right right.png')
        sys.exit(0)

    grab_cup(cup_x, cup_y, cup_z)


if __name__ == '__main__':
    main()
