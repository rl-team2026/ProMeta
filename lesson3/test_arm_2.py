"""
test_arm_workspace.py
扫描机械臂工作空间，用 pose_check 检测每个 (x, y, z) 是否可达，
最终生成 3D 可视化图。

扫描范围:
    x: -1.0 ~ 1.0 m
    y:  0.2 ~ 1.0 m
    z:  0.0 ~ 0.5 m
    步长: 0.01 m
    姿态: roll=0, pitch=0, yaw=0

用法:
    python test_arm_workspace.py
"""

import sys
import os
import time

import numpy as np

# 导入项目根目录的统一配置
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config

# ------------------------------------------------------------------ #
#  扫描参数
# ------------------------------------------------------------------ #


ROLL, PITCH, YAW = 0.0, 0.0, 0.0


def main():
    from rabo_robocap import GalaxeaA1X

    arm = GalaxeaA1X(robot_id=Config.LEFT_ARM_ID, mode='sim')

    x = 0.6
    y = -0.2
    z =0.1
    T,T_ = arm.pose_check(x, y, z, ROLL, PITCH, YAW)
    print(T,T_)
    if T :
        print(arm.move_to(x, y, z, ROLL, PITCH, YAW))



if __name__ == '__main__':
    main()
