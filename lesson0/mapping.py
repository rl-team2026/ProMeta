#!/usr/bin/env python3
"""
SLAM 建图脚本
功能：键盘遥控机器人 + slam_toolbox 在线建图 + 保存地图
用法：python3 mapping.py

按键：W/S 前进/后退, A/D 左转/右转, Space 停止, M 保存地图, Q 退出
注意：雷达仅覆盖前方 180°，建图时需多旋转覆盖盲区
"""

import os
import sys
import time
import math
import select
import termios
import tty
import subprocess

import rclpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config
from rabo_robocap import GalaxeaR1LiteChassis

# ─── 参数 ───
ROBOT_ID = Config.CHASSIS_ROBOT_ID
SCENE_ID = os.environ.get('RDTP_USER_SCENE', None)
LINEAR_SPEED = 0.15
ANGULAR_SPEED = 0.3
MAP_SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maps')
MAP_NAME = 'cafe_map'
SLAM_PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'config', 'slam_params.yaml')

# Gazebo 雷达 topic（从 config.py）
GZ_LIDAR_TOPIC = Config.LASER_SCAN_TOPIC
ROS_SCAN_TOPIC = '/scan'

HELP_TEXT = """
╔══════════════════════════════════════════╗
║        SLAM 建图 - 键盘遥控              ║
╠══════════════════════════════════════════╣
║  W / S  :  前进 / 后退                   ║
║  A / D  :  左转 / 右转                   ║
║  Space  :  停止                          ║
║  M      :  保存地图                      ║
║  Q      :  退出                          ║
║                                          ║
║  雷达仅覆盖前方180°，建图时多旋转！        ║
╚══════════════════════════════════════════╝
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


def launch_gz_lidar_bridge():
    """桥接 Gazebo 雷达数据到 ROS2 /scan"""
    cmd = [
        'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
        f'{GZ_LIDAR_TOPIC}@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
        '--ros-args', '-r', f'{GZ_LIDAR_TOPIC}:={ROS_SCAN_TOPIC}',
    ]
    print(f'[INFO] 桥接雷达: {GZ_LIDAR_TOPIC} -> {ROS_SCAN_TOPIC}')
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def launch_slam_toolbox():
    """启动 slam_toolbox 在线异步建图"""
    cmd = [
        'ros2', 'launch', 'slam_toolbox', 'online_async_launch.py',
        f'slam_params_file:={SLAM_PARAMS}',
        'use_sim_time:=true',
    ]
    print('[INFO] 启动 slam_toolbox ...')
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def save_map():
    os.makedirs(MAP_SAVE_DIR, exist_ok=True)
    map_path = os.path.join(MAP_SAVE_DIR, MAP_NAME)
    cmd = [
        'ros2', 'run', 'nav2_map_server', 'map_saver_cli',
        '-f', map_path, '--ros-args', '-p', 'save_map_timeout:=5000',
    ]
    print(f'\n[INFO] 保存地图到 {map_path} ...')
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if result.returncode == 0:
        print(f'[OK] 地图已保存: {map_path}.pgm / {map_path}.yaml')
    else:
        print(f'[ERROR] 保存失败: {result.stderr}')


def print_odom(chassis):
    odom = chassis.get_odom_data()
    if odom:
        pos = odom['position']
        ori = odom['orientation']
        siny = 2.0 * (ori['w'] * ori['z'] + ori['x'] * ori['y'])
        cosy = 1.0 - 2.0 * (ori['y'] ** 2 + ori['z'] ** 2)
        yaw = math.atan2(siny, cosy)
        print(f'\r  位置: x={pos["x"]:+.2f} y={pos["y"]:+.2f} yaw={math.degrees(yaw):+.1f}°  ',
              end='', flush=True)


def main():
    rclpy.init()
    chassis = None
    procs = []
    kb = KeyboardReader()

    try:
        print('[INFO] 连接机器人 ...')
        chassis = GalaxeaR1LiteChassis(robot_id=ROBOT_ID, mode='sim',
                                        scene_id=SCENE_ID)
        print('[OK] 机器人已连接')
        print(f'  odom topic: {chassis.odom_topic}')
        print(f'  tf topic:   {chassis.tf_topic}')

        # 只桥接雷达（odom/tf 由 SDK 处理）
        procs.append(launch_gz_lidar_bridge())
        time.sleep(2)

        procs.append(launch_slam_toolbox())
        time.sleep(3)

        print(HELP_TEXT)
        last_odom_time = 0

        while True:
            key = kb.read_key(timeout=0.1)
            if key:
                key = key.lower()
                if key == 'q':
                    print('\n[INFO] 退出 ...')
                    break
                elif key == 'w':
                    chassis.drive(LINEAR_SPEED)
                elif key == 's':
                    chassis.drive(-LINEAR_SPEED)
                elif key == 'a':
                    chassis.spin(-ANGULAR_SPEED)
                elif key == 'd':
                    chassis.spin(ANGULAR_SPEED)
                elif key == ' ':
                    chassis.stop()
                elif key == 'm':
                    chassis.stop()
                    time.sleep(0.5)
                    save_map()

            now = time.time()
            if now - last_odom_time > 0.5:
                print_odom(chassis)
                last_odom_time = now

    except KeyboardInterrupt:
        print('\n[INFO] Ctrl+C 退出')
    finally:
        kb.restore()
        if chassis:
            chassis.stop()
            time.sleep(0.5)
            chassis.shutdown()
        for p in procs:
            p.terminate()
            p.wait(timeout=5)
        rclpy.shutdown()
        print('[OK] 已清理退出')


if __name__ == '__main__':
    main()
