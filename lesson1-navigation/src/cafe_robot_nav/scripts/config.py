# ============================================================================
# config.py - 全局配置中心
# ============================================================================
#
# 配置优先级：环境变量 > 下方的默认值
#
# 使用方式：
#   from config import Config
#   print(Config.LASER_SCAN_TOPIC)
# ============================================================================

import os

# rabo 仿真命名空间
SIM_NAMESPACE = os.environ.get('SIM_NAMESPACE', 'gs_7fa85e64b3282adac7e855d4e80ebedb')

ns = '/' + SIM_NAMESPACE + '/'


class Config:
    """全局配置类。"""

    # === rabo 仿真话题 ===
    LASER_SCAN_TOPIC = ns + 'tp_lid_6cd712582955befae5d716dca82aca8b'
    ODOM_TOPIC       = ns + 'tp_odom_2db583633d0310058a6d9fb04124570f'
    TF_TOPIC         = ns + 'tp_tf'
    CMD_VEL_TOPIC    = ns + 'cmd_vel_diff'

    # === Frame IDs ===
    rabo_BASE_LINK = "base_link"

    # === 机器人物理参数 ===
    ROBOT_RADIUS = 0.22           # 内切圆半径 (米)
    MAX_LINEAR_SPEED = 0.26       # 最大线速度 (m/s)
    MAX_ANGULAR_SPEED = 1.0       # 最大角速度 (rad/s)

    # === 激光雷达参数 ===
    LASER_MAX_RANGE = 100.0       # 最大探测距离 (米)
    LASER_X = 0.3                 # 安装位置: 前方 30cm
    LASER_Y = 0.0
    LASER_Z = 0.3                 # 安装位置: 高度 30cm
