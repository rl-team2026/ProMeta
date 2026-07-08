"""
evaluate.py
验证双目定位精度，对比预测坐标与真实坐标。

用法:
    python evaluate.py
    python evaluate.py --visualize   # 可视化结果
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np

# 将当前目录加入路径以便导入
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from stereo_locator import StereoLocator

DATA_DIR = os.path.join(
    SCRIPT_DIR, '..', 'create_positon_img_data', 'data_1773569844.4680681'
)
CSV_PATH = os.path.join(DATA_DIR, 'mapping.csv')
CALIB_PATH = os.path.join(SCRIPT_DIR, 'config', 'stereo_calib.yaml')


def load_all_data():
    with open(CSV_PATH, 'r') as f:
        return list(csv.DictReader(f))


def evaluate(locator, rows, visualize=False):
    errors_x, errors_y, errors_z, errors_total = [], [], [], []
    results = []

    for i, row in enumerate(rows):
        left_name = os.path.basename(row['left_image'])
        right_name = os.path.basename(row['right_image'])
        left_path = os.path.join(DATA_DIR, left_name)
        right_path = os.path.join(DATA_DIR, right_name)

        if not os.path.exists(left_path) or not os.path.exists(right_path):
            continue

        left_img = cv2.imread(left_path)
        right_img = cv2.imread(right_path)

        gt = np.array([float(row['pos_x']), float(row['pos_y']), float(row['pos_z'])])
        result = locator.locate(left_img, right_img)

        if result is None:
            print(f'  [{i}] 定位失败')
            continue

        pred = result['world']
        err = pred - gt
        err_dist = np.linalg.norm(err)

        errors_x.append(abs(err[0]))
        errors_y.append(abs(err[1]))
        errors_z.append(abs(err[2]))
        errors_total.append(err_dist)

        results.append({
            'index': i,
            'gt': gt,
            'pred': pred,
            'error': err_dist,
            'left_img': left_img,
            'result': result,
        })

        status = 'OK' if err_dist < 0.05 else 'HIGH'
        print(f'  [{i:3d}] GT=({gt[0]:.3f},{gt[1]:.3f},{gt[2]:.3f}) '
              f'Pred=({pred[0]:.3f},{pred[1]:.3f},{pred[2]:.3f}) '
              f'Err={err_dist:.4f}m [{status}]')

    if not errors_total:
        print('没有成功的定位结果')
        return

    errors_x = np.array(errors_x)
    errors_y = np.array(errors_y)
    errors_z = np.array(errors_z)
    errors_total = np.array(errors_total)

    print(f'\n{"=" * 50}')
    print(f'评估结果 ({len(errors_total)}/{len(rows)} 组成功)')
    print(f'{"=" * 50}')
    print(f'X 轴误差:  均值={errors_x.mean():.4f}m  最大={errors_x.max():.4f}m')
    print(f'Y 轴误差:  均值={errors_y.mean():.4f}m  最大={errors_y.max():.4f}m')
    print(f'Z 轴误差:  均值={errors_z.mean():.4f}m  最大={errors_z.max():.4f}m')
    print(f'总体误差:  均值={errors_total.mean():.4f}m  '
          f'中位数={np.median(errors_total):.4f}m  '
          f'最大={errors_total.max():.4f}m')
    print(f'< 2cm: {(errors_total < 0.02).sum()}/{len(errors_total)} '
          f'({(errors_total < 0.02).mean() * 100:.1f}%)')
    print(f'< 5cm: {(errors_total < 0.05).sum()}/{len(errors_total)} '
          f'({(errors_total < 0.05).mean() * 100:.1f}%)')
    print(f'< 10cm: {(errors_total < 0.10).sum()}/{len(errors_total)} '
          f'({(errors_total < 0.10).mean() * 100:.1f}%)')

    if visualize and results:
        visualize_results(results)


def visualize_results(results):
    """可视化定位结果"""
    # 挑选最好和最差的各3个
    results_sorted = sorted(results, key=lambda r: r['error'])
    show = results_sorted[:3] + results_sorted[-3:]

    for r in show:
        img = r['left_img'].copy()
        res = r['result']
        gt = r['gt']
        pred = r['pred']

        # 画 bbox
        if res['bbox']:
            x1, y1, x2, y2 = res['bbox']
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 画中心点
        u, v = res['left_uv']
        cv2.circle(img, (u, v), 4, (0, 0, 255), -1)

        # 显示坐标
        text_gt = f'GT: ({gt[0]:.3f}, {gt[1]:.3f}, {gt[2]:.3f})'
        text_pred = f'Pred: ({pred[0]:.3f}, {pred[1]:.3f}, {pred[2]:.3f})'
        text_err = f'Err: {r["error"]:.4f}m'

        cv2.putText(img, text_gt, (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        cv2.putText(img, text_pred, (5, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        cv2.putText(img, text_err, (5, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)

        # 放大显示
        img_large = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR)
        cv2.imshow(f'Sample {r["index"]} (err={r["error"]:.4f}m)', img_large)

    print('\n按任意键关闭可视化窗口...')
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Evaluate stereo localization')
    parser.add_argument('--visualize', action='store_true', help='可视化结果')
    args = parser.parse_args()

    if not os.path.exists(CALIB_PATH):
        print(f'错误: 找不到标定文件 {CALIB_PATH}')
        print('请先运行 calibrate_from_data.py')
        sys.exit(1)

    locator = StereoLocator(CALIB_PATH)
    rows = load_all_data()

    print(f'=== 双目定位精度评估 ===')
    print(f'数据: {len(rows)} 组\n')

    evaluate(locator, rows, visualize=args.visualize)


if __name__ == '__main__':
    main()
