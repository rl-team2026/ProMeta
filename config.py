# ============================================================================
# config.py - 全局配置中心（项目根目录）
# ============================================================================
#
# 所有 lesson 共用的 rabo 话题配置。修改 topic 名称只需改这一个文件。
#
# 配置优先级：环境变量 > 下方的默认值
#
# 使用方式：
#   # 在任意 lesson 目录下
#   import sys, os
#   sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
#   from config import Config
# ============================================================================

import os

# rabo 仿真命名空间（通过环境变量覆盖）
SIM_NAMESPACE = os.environ.get('ROS2_NAMESPACE', '')
ns = '/' + SIM_NAMESPACE + '/' if SIM_NAMESPACE else '/'  # 确保以 '/' 结尾，方便拼接话题名称


class Config:
    """全局配置类。"""
    # ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ 如下配置需根据真实场景信息修改 ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ ⬇ #
    # === rabo 仿真话题 ===
    WORLD_ID = 'ww9f8b86e83c534462a65579d1407dc59f'
    COFFEE_CUP_ID = 'thing_e8122bce-fa41-4f9a-88db-b85189ca46d1'

    # 雷达、相机等传感器话题
    LASER_SCAN_TOPIC = ns + 'tp_lid_6cd712582955befae5d716dca82aca8b'
    LEFT_CAM_TOPIC   = ns + 'r79c097_tp_cam_7eb42363ad'
    RIGHT_CAM_TOPIC  = ns + 'r79c097_tp_cam_d44b157f98'
    
    # 机器人组件 ID（用于控制机械臂、底盘等）
    CHASSIS_ROBOT_ID = 're999348215a38fdd48f6bce9ae0c5afc'
    LEFT_ARM_ID = 'r5902741ad49af8ee10fe3cd8e9379aee'
    LEFT_GRIPPER_ID = 'r6ea45fbb101f17a397ca75e73f8781b6'
    RIGHT_ARM_ID = 'r14aa617ed15cd640b291e44bbdde1e7f'
    RIGHT_GRIPPER_ID = 'r2ecb8bfe9b14a55d28aca540d75f2d85'
    TORSO_ID = 'r79c097faba19548f47d57a614d803edb'

    # 聊天控件 ID
    REMOTE_ID = 'ccc183c575fbcb30978bd2972a8640c53'
    CHAT_WIDGET_ID = 'd99ab52359014b409d1ef5394d126b29'

    # ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ 如上配置需根据真实场景信息修改 ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ ⬆ #



    CHASSIS_MODE     = 'sim'              # 'sim' 或 'real'

    # Twist 分解阈值
    ANGULAR_PRIORITY_THRESHOLD = 0.08     # rad/s，超过此值且无线速时旋转
    LINEAR_MIN_THRESHOLD       = 0.01     # m/s，低于此值视为停止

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


    # === 机械臂坐标偏移（底盘中心 → 机械臂原点） ===
    ARM_OFFSET_X = 0.09          # 机械臂比底盘中心靠前 0.09m
    ARM_OFFSET_Y = 0.335          # 机械臂在底盘中心左右侧 0.335m
    ARM_OFFSET_Z = 0.985         # 机械臂底座高度 0.985m
    GRIPPER_LENGTH = -0.02         # 夹爪长度补偿
