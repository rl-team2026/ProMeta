import sys
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

import numpy as np
import cv2
from sensor_msgs.msg import Image

# 导入项目根目录的统一配置
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config

from rabo_robocap import GalaxeaR1LiteChassis


def main():
    rclpy.init()
    chassis = GalaxeaR1LiteChassis(robot_id=Config.CHASSIS_ROBOT_ID, mode=Config.CHASSIS_MODE)
    # chassis.drive(0.5)
    chassis.spin(0.3)     # 顺时针 0.3 rad/s
    time.sleep(9)
    chassis.stop()
    chassis.drive(0.2)


if __name__ == '__main__':
    main()
