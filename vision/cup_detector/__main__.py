"""
命令行入口。

用法:
    python -m cup_detector left.png right.png
    python -m cup_detector --left left.png --right right.png
"""

import argparse
import sys
import time

import cv2

from .detector import CupDetector


def main():
    parser = argparse.ArgumentParser(description='双目杯子检测与3D定位')
    parser.add_argument('images', nargs='*', help='左目图片 右目图片')
    parser.add_argument('--left', type=str, help='左目图片路径')
    parser.add_argument('--right', type=str, help='右目图片路径')
    parser.add_argument('--onnx', type=str, default=None, help='ONNX 模型路径')
    parser.add_argument('--calib', type=str, default=None, help='标定文件路径')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    args = parser.parse_args()

    # 解析图片路径
    if args.left and args.right:
        left_path, right_path = args.left, args.right
    elif len(args.images) == 2:
        left_path, right_path = args.images
    else:
        parser.error('请提供左右目图片: python -m cup_detector left.png right.png')

    left_img = cv2.imread(left_path)
    right_img = cv2.imread(right_path)
    if left_img is None:
        print(f'错误: 无法读取左目图片 {left_path}', file=sys.stderr)
        sys.exit(1)
    if right_img is None:
        print(f'错误: 无法读取右目图片 {right_path}', file=sys.stderr)
        sys.exit(1)

    detector = CupDetector(
        onnx_path=args.onnx,
        calib_path=args.calib,
        conf_threshold=args.conf,
    )

    t0 = time.perf_counter()
    result = detector.detect(left_img, right_img)
    elapsed = (time.perf_counter() - t0) * 1000

    if result is None:
        print('未检测到杯子')
        sys.exit(0)

    x, y, z = result.position
    print(f'检测到杯子:')
    print(f'  世界坐标: x={x:.4f}  y={y:.4f}  z={z:.4f}  (米)')
    print(f'  置信度:   {result.confidence:.2f}')
    print(f'  视差:     {result.disparity:.1f} px')
    print(f'  耗时:     {elapsed:.1f} ms')


if __name__ == '__main__':
    main()
