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
X_MIN, X_MAX = 0.0, 0.8
Y_MIN, Y_MAX = -0.35, 0.35
Z_MIN, Z_MAX = 0.0, 0.2
XY_STEP = 0.02
Z_STEP = 0.04

ROLL, PITCH, YAW = 0.0, 0.0, 0.0


def main():
    from rabo_robocap import GalaxeaA1X

    arm = GalaxeaA1X(robot_id=Config.LEFT_ARM_ID, mode='sim')

    xs = np.arange(X_MIN, X_MAX + XY_STEP / 2, XY_STEP)
    ys = np.arange(Y_MIN, Y_MAX + XY_STEP / 2, XY_STEP)
    zs = np.arange(Z_MIN, Z_MAX + Z_STEP / 2, Z_STEP)

    total = len(xs) * len(ys) * len(zs)
    print(f'扫描范围: x[{X_MIN}~{X_MAX}] y[{Y_MIN}~{Y_MAX}] z[{Z_MIN}~{Z_MAX}]')
    print(f'步长: xy={XY_STEP} m, z={Z_STEP} m')
    print(f'总检测点数: {total:,}')
    print()

    reachable_points = []
    checked = 0
    t_start = time.time()

    for xi, x in enumerate(xs):
        for yi, y in enumerate(ys):
            for z in zs:
                ok, reason = arm.pose_check(x, y, z, ROLL, PITCH, YAW)
                if ok:
                    reachable_points.append((x, y, z))
                checked += 1

            # 每完成一行 z 扫描打印进度
            if checked % 10 == 0 or checked == total:
                elapsed = time.time() - t_start
                pct = checked / total * 100
                speed = checked / elapsed if elapsed > 0 else 0
                eta = (total - checked) / speed if speed > 0 else 0
                print(f'  进度: {checked:>10,}/{total:,} ({pct:5.1f}%)  '
                      f'可达: {len(reachable_points):,}  '
                      f'速度: {speed:.0f} pts/s  '
                      f'预计剩余: {eta:.0f}s')

    arm.shutdown()

    elapsed = time.time() - t_start
    print(f'\n扫描完成! 耗时: {elapsed:.1f}s')
    print(f'总点数: {total:,}  可达: {len(reachable_points):,}  '
          f'比例: {len(reachable_points)/total*100:.1f}%')

    if not reachable_points:
        print('没有可达点，无法生成图形。')
        return

    # ------------------------------------------------------------------ #
    #  可视化
    # ------------------------------------------------------------------ #
    import matplotlib.pyplot as plt

    points = np.array(reachable_points)
    px, py, pz = points[:, 0], points[:, 1], points[:, 2]

    fig = plt.figure(figsize=(14, 5))

    # 3D 散点图
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(px, py, pz, c=pz, cmap='viridis', s=0.1, alpha=0.3)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D Reachable Workspace')

    # XY 投影（俯视图）
    ax2 = fig.add_subplot(132)
    ax2.scatter(px, py, c='steelblue', s=0.05, alpha=0.3)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('XY Projection (Top View)')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)

    # XZ 投影（侧视图）
    ax3 = fig.add_subplot(133)
    ax3.scatter(px, pz, c='coral', s=0.05, alpha=0.3)
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Z (m)')
    ax3.set_title('XZ Projection (Side View)')
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arm_workspace.png')
    plt.savefig(out_path, dpi=150)
    print(f'\n图片已保存: {out_path}')
    plt.show()


if __name__ == '__main__':
    main()
