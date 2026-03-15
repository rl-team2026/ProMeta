"""
prepare_data.py
从 mapping.csv 随机抽取 50 组数据，构建 YOLO 数据集目录结构。
用户需在运行后使用 label_helper.py 手动标注。

用法:
    python prepare_data.py
"""

import csv
import os
import random
import shutil
import yaml

# ------------------------------------------------------------------ #
#  路径配置                                                            #
# ------------------------------------------------------------------ #

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(
    SCRIPT_DIR, '..', 'create_positon_img_data', 'data_1773569844.4680681'
)
CSV_PATH = os.path.join(DATA_DIR, 'mapping.csv')

DATASET_DIR = os.path.join(SCRIPT_DIR, 'dataset')
TRAIN_IMG_DIR = os.path.join(DATASET_DIR, 'images', 'train')
VAL_IMG_DIR = os.path.join(DATASET_DIR, 'images', 'val')
TRAIN_LBL_DIR = os.path.join(DATASET_DIR, 'labels', 'train')
VAL_LBL_DIR = os.path.join(DATASET_DIR, 'labels', 'val')

SAMPLE_COUNT = 50
TRAIN_COUNT = 40
SEED = 42


def load_csv():
    with open(CSV_PATH, 'r') as f:
        reader = csv.DictReader(f)
        return list(reader)


def main():
    rows = load_csv()
    print(f'共 {len(rows)} 条记录')

    random.seed(SEED)
    sampled = random.sample(rows, min(SAMPLE_COUNT, len(rows)))
    random.shuffle(sampled)

    train_rows = sampled[:TRAIN_COUNT]
    val_rows = sampled[TRAIN_COUNT:]

    # 创建目录
    for d in [TRAIN_IMG_DIR, VAL_IMG_DIR, TRAIN_LBL_DIR, VAL_LBL_DIR]:
        os.makedirs(d, exist_ok=True)

    # 复制图片
    copied = 0
    for split, rows_split, img_dir in [
        ('train', train_rows, TRAIN_IMG_DIR),
        ('val', val_rows, VAL_IMG_DIR),
    ]:
        for row in rows_split:
            # left_image 格式: "data/left_00000_xxx.png"
            left_basename = os.path.basename(row['left_image'])
            src = os.path.join(DATA_DIR, left_basename)
            dst = os.path.join(img_dir, left_basename)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                copied += 1
            else:
                print(f'  警告: 找不到 {src}')

    print(f'已复制 {copied} 张左目图像 (train={TRAIN_COUNT}, val={SAMPLE_COUNT - TRAIN_COUNT})')

    # 生成 dataset.yaml
    yaml_path = os.path.join(DATASET_DIR, 'dataset.yaml')
    dataset_config = {
        'path': os.path.abspath(DATASET_DIR),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'cup'},
        'nc': 1,
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)

    print(f'dataset.yaml 已生成: {yaml_path}')
    print()
    print('下一步: 运行 label_helper.py 对图片进行标注')
    print(f'  python label_helper.py --split train')
    print(f'  python label_helper.py --split val')


if __name__ == '__main__':
    main()
