#!/usr/bin/env python3
"""Navigator 使用示例"""

import os
import sys
import math

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import Config
from navigator import Navigator

MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maps', 'map.yaml')


def main():
    nav = Navigator(
        robot_id=Config.CHASSIS_ROBOT_ID,
        laser_topic=Config.LASER_SCAN_TOPIC,
        map_path=MAP_PATH,
        mode=Config.CHASSIS_MODE,
    )

    try:
        # 获取当前位置
        x, y, yaw = nav.get_pose()
        if x is not None:
            print(f'当前位置: ({x:.3f}, {y:.3f}), yaw={math.degrees(yaw):.1f}°')

        # 导航到目标
        success = nav.nav_to(2.55, -3.0, math.radians(180))
        print(f'导航结果: {"成功" if success else "失败"}')

    except KeyboardInterrupt:
        print('\n中断')
    finally:
        nav.shutdown()


if __name__ == '__main__':
    main()
