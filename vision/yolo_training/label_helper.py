"""
label_helper.py
轻量级 OpenCV 标注工具，专为单类别（cup）标注优化。
鼠标拖拽画框，自动保存为 YOLO 格式。

用法:
    python label_helper.py --split train
    python label_helper.py --split val

快捷键:
    鼠标左键拖拽  - 画 bounding box
    s / Enter     - 保存当前标注并跳到下一张
    d             - 删除当前标注，重新画框
    a             - 上一张图片
    q / Esc       - 退出
    n             - 跳过（不标注）到下一张
"""

import argparse
import glob
import os

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, 'dataset')

# 标注状态
drawing = False
ix, iy = -1, -1
bbox = None       # (x1, y1, x2, y2)
img_display = None
img_clean = None


def mouse_callback(event, x, y, flags, param):
    global drawing, ix, iy, bbox, img_display, img_clean

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        bbox = None

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        img_display = img_clean.copy()
        cv2.rectangle(img_display, (ix, iy), (x, y), (0, 255, 0), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1, y1 = min(ix, x), min(iy, y)
        x2, y2 = max(ix, x), max(iy, y)
        if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
            bbox = (x1, y1, x2, y2)
            img_display = img_clean.copy()
            cv2.rectangle(img_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f'cup'
            cv2.putText(img_display, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def save_yolo_label(label_path, bbox_xyxy, img_shape):
    """将 bbox (x1,y1,x2,y2) 保存为 YOLO 格式"""
    h, w = img_shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    with open(label_path, 'w') as f:
        f.write(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')


def main():
    global bbox, img_display, img_clean

    parser = argparse.ArgumentParser(description='Cup bbox annotation tool')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val'], help='train or val')
    args = parser.parse_args()

    img_dir = os.path.join(DATASET_DIR, 'images', args.split)
    lbl_dir = os.path.join(DATASET_DIR, 'labels', args.split)
    os.makedirs(lbl_dir, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(img_dir, '*.png')))
    if not img_paths:
        print(f'没有找到图片: {img_dir}')
        return

    # 统计已标注数量
    labeled = sum(1 for p in img_paths
                  if os.path.exists(os.path.join(
                      lbl_dir, os.path.splitext(os.path.basename(p))[0] + '.txt')))
    print(f'共 {len(img_paths)} 张图片，已标注 {labeled} 张')

    # 找到第一张未标注的
    start_idx = 0
    for i, p in enumerate(img_paths):
        lbl_path = os.path.join(
            lbl_dir, os.path.splitext(os.path.basename(p))[0] + '.txt')
        if not os.path.exists(lbl_path):
            start_idx = i
            break

    cv2.namedWindow('Label Helper', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Label Helper', 640, 480)
    cv2.setMouseCallback('Label Helper', mouse_callback)

    idx = start_idx
    while 0 <= idx < len(img_paths):
        img_path = img_paths[idx]
        basename = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, basename + '.txt')
        already_labeled = os.path.exists(lbl_path)

        img = cv2.imread(img_path)
        if img is None:
            print(f'无法读取: {img_path}')
            idx += 1
            continue

        # 放大显示
        scale = 2
        img_large = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale),
                               interpolation=cv2.INTER_NEAREST)

        img_clean = img_large.copy()
        img_display = img_large.copy()
        bbox = None

        # 如果已有标注，加载并显示
        if already_labeled:
            with open(lbl_path, 'r') as f:
                parts = f.readline().strip().split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    h, w = img_large.shape[:2]
                    x1 = int((cx - bw / 2) * w)
                    y1 = int((cy - bh / 2) * h)
                    x2 = int((cx + bw / 2) * w)
                    y2 = int((cy + bh / 2) * h)
                    bbox = (x1, y1, x2, y2)
                    cv2.rectangle(img_display, (x1, y1), (x2, y2), (0, 200, 255), 2)
                    cv2.putText(img_display, 'cup (saved)', (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        status = '[LABELED]' if already_labeled else '[unlabeled]'
        title = f'{status} [{idx + 1}/{len(img_paths)}] {basename}'
        cv2.putText(img_display, title, (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        while True:
            cv2.imshow('Label Helper', img_display)
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q') or key == 27:  # q / Esc
                cv2.destroyAllWindows()
                print(f'已退出。标注进度: {idx + 1}/{len(img_paths)}')
                return

            elif key == ord('s') or key == 13:  # s / Enter - 保存
                if bbox is not None:
                    # bbox 是在放大图上的坐标，需要缩回原图比例
                    x1, y1, x2, y2 = bbox
                    save_yolo_label(lbl_path, bbox, img_large.shape)
                    print(f'  已保存: {basename}.txt')
                elif already_labeled:
                    print(f'  保留已有标注: {basename}.txt')
                else:
                    print(f'  跳过（无标注）: {basename}')
                idx += 1
                break

            elif key == ord('n'):  # 跳过
                idx += 1
                break

            elif key == ord('a'):  # 上一张
                idx = max(0, idx - 1)
                break

            elif key == ord('d'):  # 删除标注
                bbox = None
                img_display = img_clean.copy()
                cv2.putText(img_display, f'[cleared] [{idx + 1}/{len(img_paths)}]',
                            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                if os.path.exists(lbl_path):
                    os.remove(lbl_path)
                    print(f'  已删除标注: {basename}.txt')

    cv2.destroyAllWindows()

    # 统计最终结果
    total_labeled = sum(1 for p in img_paths
                        if os.path.exists(os.path.join(
                            lbl_dir,
                            os.path.splitext(os.path.basename(p))[0] + '.txt')))
    print(f'\n标注完成！{args.split} 集: {total_labeled}/{len(img_paths)} 已标注')


if __name__ == '__main__':
    main()
