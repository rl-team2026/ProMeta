"""
train.py
使用 ultralytics YOLOv8n 微调杯子检测模型，并导出 ONNX。

前置条件:
    1. 已运行 prepare_data.py 构建数据集
    2. 已用 label_helper.py 完成标注
    3. 已安装 ultralytics: pip install ultralytics

用法:
    python train.py
    python train.py --epochs 100 --imgsz 640
"""

import argparse
import os
import time

from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_YAML = os.path.join(SCRIPT_DIR, 'dataset', 'dataset.yaml')
CONFIG_DIR = os.path.join(SCRIPT_DIR, '..', 'config')


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8n for cup detection')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--imgsz', type=int, default=320, help='输入图像大小')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='预训练模型 (默认 yolov8n.pt)')
    args = parser.parse_args()

    # 检查数据集
    if not os.path.exists(DATASET_YAML):
        print(f'错误: 找不到 {DATASET_YAML}')
        print('请先运行 prepare_data.py')
        return

    # 检查标注
    labels_dir = os.path.join(SCRIPT_DIR, 'dataset', 'labels', 'train')
    label_count = len([f for f in os.listdir(labels_dir) if f.endswith('.txt')]) \
        if os.path.exists(labels_dir) else 0
    if label_count == 0:
        print('错误: 训练集无标注文件')
        print('请先运行 label_helper.py --split train')
        return
    print(f'训练集标注数量: {label_count}')

    # 加载预训练模型
    model = YOLO(args.model)

    # 训练
    results = model.train(
        data=DATASET_YAML,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name='cup_detector',
        project=os.path.join(SCRIPT_DIR, 'runs'),
        exist_ok=True,
    )

    # 导出 ONNX
    os.makedirs(CONFIG_DIR, exist_ok=True)
    best_model_path = os.path.join(
        SCRIPT_DIR, 'runs', 'cup_detector', 'weights', 'best.pt'
    )
    if os.path.exists(best_model_path):
        best_model = YOLO(best_model_path)
        onnx_path = best_model.export(format='onnx', imgsz=args.imgsz)
        # 复制到 config 目录
        import shutil
        model_name = f'y{int(time.time() * 1000)}.onnx'
        dst = os.path.join(CONFIG_DIR, model_name)
        shutil.copy2(onnx_path, dst)
        print(f'\nONNX 模型已导出: {dst}')
    else:
        print(f'警告: 找不到最佳模型 {best_model_path}')

    print('\n训练完成！')


if __name__ == '__main__':
    main()
