#!/usr/bin/env python3
"""
双目视觉杯子识别 Demo
=====================
从 img/ 目录加载左右相机图片，调用 CupDetector 进行识别和 3D 定位。

用法:
    python run.py
"""

import os
import sys
import time

import cv2

# 将 lesson2 目录加入搜索路径，以便导入 cup_detector
LESSON2_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, LESSON2_DIR)

from cup_detector import CupDetector

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'img')
LEFT_IMG = os.path.join(IMG_DIR, 'left.png')
RIGHT_IMG = os.path.join(IMG_DIR, 'right.png')


def main():
    # 加载图片
    for path in (LEFT_IMG, RIGHT_IMG):
        if not os.path.exists(path):
            print(f'[ERROR] 图片不存在: {path}')
            sys.exit(1)

    left = cv2.imread(LEFT_IMG)
    right = cv2.imread(RIGHT_IMG)

    if left is None or right is None:
        print('[ERROR] 图片读取失败，请检查文件格式')
        sys.exit(1)

    print(f'左目图像: {LEFT_IMG}  ({left.shape[1]}×{left.shape[0]})')
    print(f'右目图像: {RIGHT_IMG}  ({right.shape[1]}×{right.shape[0]})')
    print()

    # 初始化检测器
    detector = CupDetector(cup_type='ice', conf_threshold=0.05)

    # 执行检测
    t0 = time.perf_counter()
    result = detector.detect(left, right)
    elapsed = (time.perf_counter() - t0) * 1000

    if result is None:
        print('[RESULT] 未检测到杯子')
        return

    x, y, z = result.position
    cx, cy, cz = result.camera_position
    lu, lv = result.left_pixel
    ru, rv = result.right_pixel

    print('=' * 50)
    print('  检测结果')
    print('=' * 50)
    print(f'  世界坐标:   x={x:.4f}  y={y:.4f}  z={z:.4f}  (米)')
    print(f'  相机坐标:   x={cx:.4f}  y={cy:.4f}  z={cz:.4f}  (米)')
    print(f'  左目像素:   u={lu:.1f}  v={lv:.1f}')
    print(f'  右目像素:   u={ru:.1f}  v={rv:.1f}')
    print(f'  视差:       {result.disparity:.1f} px')
    print(f'  置信度:     {result.confidence:.2f}')
    print(f'  耗时:       {elapsed:.1f} ms')
    print('=' * 50)


if __name__ == '__main__':
    main()
