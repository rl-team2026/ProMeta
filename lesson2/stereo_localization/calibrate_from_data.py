"""
calibrate_from_data.py
从已有的100组（图像 + 真实3D坐标）数据中回归相机内外参。

原理:
    1. 用颜色+轮廓检测在左/右图像中找到杯子像素中心
    2. 利用 100 组 (3D世界坐标, 2D像素坐标) 对应关系
    3. 通过 cv2.solvePnP 求解相机外参
    4. 通过最小二乘拟合相机内参和基线

用法:
    python calibrate_from_data.py
    python calibrate_from_data.py --data-dir ../create_positon_img_data/data_xxx
    python calibrate_from_data.py --data-dir ../create_positon_img_data/data_xxx --output stereo_calib_ice.yaml
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.join(
    SCRIPT_DIR, '..', 'create_positon_img_data', 'data_1773569844.4680681'
)
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'config')


def detect_cup_center(img):
    """
    在图像中检测杯子中心（深色圆柱体在浅色大理石上）。
    返回 (u, v, bw, bh) 像素坐标和bbox尺寸，失败返回 None。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h, w = mask.shape
    mask[:h // 3, :] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 杯子特征: 面积 200~2000, 宽高比 0.4~1.2（竖直圆柱体）
    valid = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (150 < area < 3000):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = bw / bh if bh > 0 else 0
        if 0.3 < aspect < 1.5:
            valid.append(c)

    if not valid:
        return None

    # 取面积最大的符合条件的轮廓
    best = max(valid, key=cv2.contourArea)
    M = cv2.moments(best)
    if M['m00'] == 0:
        return None

    cx = M['m10'] / M['m00']
    cy = M['m01'] / M['m00']
    _, _, bw, bh = cv2.boundingRect(best)
    return (cx, cy, bw, bh)


def load_data(data_dir, csv_path):
    """加载所有数据并检测杯子像素坐标"""
    with open(csv_path, 'r') as f:
        rows = list(csv.DictReader(f))

    results = []
    for i, row in enumerate(rows):
        left_name = os.path.basename(row['left_image'])
        right_name = os.path.basename(row['right_image'])
        left_path = os.path.join(data_dir, left_name)
        right_path = os.path.join(data_dir, right_name)

        if not os.path.exists(left_path) or not os.path.exists(right_path):
            continue

        left_img = cv2.imread(left_path)
        right_img = cv2.imread(right_path)

        left_det = detect_cup_center(left_img)
        right_det = detect_cup_center(right_img)

        if left_det is None or right_det is None:
            print(f'  [{i}] 检测失败，跳过')
            continue

        world_pos = np.array([
            float(row['pos_x']),
            float(row['pos_y']),
            float(row['pos_z']),
        ])

        results.append({
            'world': world_pos,
            'left_uv': np.array([left_det[0], left_det[1]], dtype=float),
            'right_uv': np.array([right_det[0], right_det[1]], dtype=float),
            'left_bbox_size': np.array([left_det[2], left_det[3]], dtype=float),
            'right_bbox_size': np.array([right_det[2], right_det[3]], dtype=float),
            'disparity': float(left_det[0] - right_det[0]),
        })

    print(f'成功检测 {len(results)}/{len(rows)} 组数据')
    return results


def rodrigues_to_matrix(rvec):
    """罗德里格斯向量 → 旋转矩阵"""
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    return R


def project_point(world_pt, fx, fy, cx, cy, rvec, tvec):
    """将世界坐标投影到像素坐标"""
    R = rodrigues_to_matrix(rvec)
    p_cam = R @ world_pt + tvec
    u = fx * p_cam[0] / p_cam[2] + cx
    v = fy * p_cam[1] / p_cam[2] + cy
    return u, v, p_cam[2]


def calibrate(data):
    """
    从数据中回归相机参数。

    使用 scipy.optimize.least_squares 直接优化:
    - 左相机内参 (fx, fy, cx, cy)
    - 左相机外参 (rvec, tvec) — 世界到相机的变换
    - 基线 B（右相机相对左相机的水平偏移）

    最小化左右相机的重投影误差。
    """
    obj_points = np.array([d['world'] for d in data], dtype=np.float64)
    left_pixels = np.array([d['left_uv'] for d in data], dtype=np.float64)
    right_pixels = np.array([d['right_uv'] for d in data], dtype=np.float64)
    left_bbox = np.array([d['left_bbox_size'] for d in data], dtype=np.float64)
    right_bbox = np.array([d['right_bbox_size'] for d in data], dtype=np.float64)
    n = len(data)

    # ---------- Step 1: 用 cv2.solvePnP 得到初始外参 ---------- #
    img_w, img_h = 320, 240
    fx0 = fy0 = 200.0
    cx0, cy0 = img_w / 2.0, img_h / 2.0

    K_init = np.array([[fx0, 0, cx0],
                       [0, fy0, cy0],
                       [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros(4)

    success, rvec_init, tvec_init = cv2.solvePnP(
        obj_points.reshape(-1, 1, 3),
        left_pixels.reshape(-1, 1, 2),
        K_init, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        print('solvePnP 失败，使用默认初始值')
        rvec_init = np.zeros(3)
        tvec_init = np.array([0, 0, 5.0])
    else:
        rvec_init = rvec_init.flatten()
        tvec_init = tvec_init.flatten()

    B_init = 0.1
    # 初始杯子真实尺寸猜测（米）
    W_cup_init = 0.05   # 宽度
    H_cup_init = 0.08   # 高度

    print(f'初始参数:')
    print(f'  fx={fx0:.1f}, fy={fy0:.1f}, cx={cx0:.1f}, cy={cy0:.1f}')
    print(f'  rvec={rvec_init}')
    print(f'  tvec={tvec_init}')
    print(f'  W_cup={W_cup_init}, H_cup={H_cup_init}')

    # ---------- Step 2: 联合优化 ---------- #
    # 参数: [fx, fy, cx, cy, r1, r2, r3, t1, t2, t3, B, W_cup, H_cup]
    # W_cup, H_cup 是杯子真实宽高（未知但恒定），作为待优化参数
    x0 = np.array([
        fx0, fy0, cx0, cy0,
        rvec_init[0], rvec_init[1], rvec_init[2],
        tvec_init[0], tvec_init[1], tvec_init[2],
        B_init, W_cup_init, H_cup_init
    ])

    # 尺寸残差的权重（像素坐标和bbox尺寸量纲不同，需要平衡）
    SIZE_WEIGHT = 1.0

    def residuals(x):
        fx, fy, cx, cy = x[0], x[1], x[2], x[3]
        rvec = x[4:7]
        tvec = x[7:10]
        B = x[10]
        W_cup, H_cup = x[11], x[12]
        R = rodrigues_to_matrix(rvec)

        # 每个数据点: 4个位置残差 + 4个尺寸残差 = 8个
        res = np.zeros(8 * n)
        for i in range(n):
            p_cam = R @ obj_points[i] + tvec
            Z = p_cam[2]
            if Z <= 0:
                res[8 * i:8 * i + 8] = 1000.0
                continue

            # --- 位置残差（左相机） ---
            u_l_pred = fx * p_cam[0] / Z + cx
            v_l_pred = fy * p_cam[1] / Z + cy
            res[8 * i] = u_l_pred - left_pixels[i, 0]
            res[8 * i + 1] = v_l_pred - left_pixels[i, 1]

            # --- 位置残差（右相机） ---
            p_cam_r = p_cam.copy()
            p_cam_r[0] -= B
            u_r_pred = fx * p_cam_r[0] / p_cam_r[2] + cx
            v_r_pred = fy * p_cam_r[1] / p_cam_r[2] + cy
            res[8 * i + 2] = u_r_pred - right_pixels[i, 0]
            res[8 * i + 3] = v_r_pred - right_pixels[i, 1]

            # --- 尺寸残差（左相机） ---
            # 杯子在图中的像素宽度 = fx * W_cup / Z
            # 杯子在图中的像素高度 = fy * H_cup / Z
            bw_l_pred = fx * W_cup / Z
            bh_l_pred = fy * H_cup / Z
            res[8 * i + 4] = (bw_l_pred - left_bbox[i, 0]) * SIZE_WEIGHT
            res[8 * i + 5] = (bh_l_pred - left_bbox[i, 1]) * SIZE_WEIGHT

            # --- 尺寸残差（右相机） ---
            Z_r = p_cam_r[2]
            bw_r_pred = fx * W_cup / Z_r
            bh_r_pred = fy * H_cup / Z_r
            res[8 * i + 6] = (bw_r_pred - right_bbox[i, 0]) * SIZE_WEIGHT
            res[8 * i + 7] = (bh_r_pred - right_bbox[i, 1]) * SIZE_WEIGHT

        return res

    result = least_squares(residuals, x0, method='lm', max_nfev=10000)

    fx, fy, cx, cy = result.x[0], result.x[1], result.x[2], result.x[3]
    rvec = result.x[4:7]
    tvec = result.x[7:10]
    B = result.x[10]
    W_cup, H_cup = result.x[11], result.x[12]
    R = rodrigues_to_matrix(rvec)

    print(f'\n--- 优化结果 ---')
    print(f'  fx = {fx:.2f}')
    print(f'  fy = {fy:.2f}')
    print(f'  cx = {cx:.2f}')
    print(f'  cy = {cy:.2f}')
    print(f'  rvec = {rvec}')
    print(f'  tvec = {tvec}')
    print(f'  B = {B:.6f} m')
    print(f'  W_cup = {W_cup:.4f} m ({W_cup*100:.1f} cm)')
    print(f'  H_cup = {H_cup:.4f} m ({H_cup*100:.1f} cm)')
    print(f'  R =\n{R}')
    print(f'  优化残差: {result.cost:.4f}')

    # ---------- Step 3: 验证 ---------- #
    reproj_errors_left = []
    reproj_errors_right = []
    size_errors_left = []
    for i in range(n):
        u_pred, v_pred, Z = project_point(obj_points[i], fx, fy, cx, cy, rvec, tvec)
        err = np.sqrt((u_pred - left_pixels[i, 0]) ** 2 +
                      (v_pred - left_pixels[i, 1]) ** 2)
        reproj_errors_left.append(err)

        # 尺寸误差
        bw_pred = fx * W_cup / Z
        bh_pred = fy * H_cup / Z
        size_err = np.sqrt((bw_pred - left_bbox[i, 0]) ** 2 +
                           (bh_pred - left_bbox[i, 1]) ** 2)
        size_errors_left.append(size_err)

        # 右相机
        p_cam = R @ obj_points[i] + tvec
        p_cam_r = p_cam.copy()
        p_cam_r[0] -= B
        u_r_pred = fx * p_cam_r[0] / p_cam_r[2] + cx
        v_r_pred = fy * p_cam_r[1] / p_cam_r[2] + cy
        err_r = np.sqrt((u_r_pred - right_pixels[i, 0]) ** 2 +
                        (v_r_pred - right_pixels[i, 1]) ** 2)
        reproj_errors_right.append(err_r)

    reproj_errors_left = np.array(reproj_errors_left)
    reproj_errors_right = np.array(reproj_errors_right)
    size_errors_left = np.array(size_errors_left)
    print(f'\n--- 重投影误差 ---')
    print(f'  左相机位置: 平均={reproj_errors_left.mean():.2f}px  '
          f'最大={reproj_errors_left.max():.2f}px')
    print(f'  右相机位置: 平均={reproj_errors_right.mean():.2f}px  '
          f'最大={reproj_errors_right.max():.2f}px')
    print(f'  左相机尺寸: 平均={size_errors_left.mean():.2f}px  '
          f'最大={size_errors_left.max():.2f}px')

    K_left = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    K_right = K_left.copy()

    return {
        'K_left': K_left,
        'K_right': K_right,
        'R': R,
        't': tvec,
        'baseline': float(abs(B)),
        'fx': float(fx),
        'fy': float(fy),
        'cx': float(cx),
        'cy': float(cy),
        'cup_width': float(W_cup),
        'cup_height': float(H_cup),
    }


def save_calibration(calib, calib_path):
    """保存标定结果为 YAML"""
    os.makedirs(os.path.dirname(calib_path), exist_ok=True)

    fs = cv2.FileStorage(calib_path, cv2.FILE_STORAGE_WRITE)
    fs.write('camera_matrix_left', calib['K_left'])
    fs.write('camera_matrix_right', calib['K_right'])
    fs.write('R', calib['R'])
    fs.write('t', calib['t'].reshape(3, 1))
    fs.write('baseline', calib['baseline'])
    fs.write('fx', calib['fx'])
    fs.write('fy', calib['fy'])
    fs.write('cx', calib['cx'])
    fs.write('cy', calib['cy'])
    # 仿真相机无畸变
    fs.write('dist_coeffs_left', np.zeros(5))
    fs.write('dist_coeffs_right', np.zeros(5))
    # 杯子真实尺寸（优化得到）
    if 'cup_width' in calib:
        fs.write('cup_width', calib['cup_width'])
        fs.write('cup_height', calib['cup_height'])
    fs.release()
    print(f'\n标定结果已保存: {calib_path}')


def main():
    parser = argparse.ArgumentParser(description='从数据回归相机参数')
    parser.add_argument('--data-dir', type=str, default=_DEFAULT_DATA_DIR,
                        help='数据目录路径（包含 mapping.csv 和图片）')
    parser.add_argument('--output', type=str, default='stereo_calib.yaml',
                        help='输出标定文件名（保存到 config/ 目录下）')
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    csv_path = os.path.join(data_dir, 'mapping.csv')
    calib_path = os.path.join(CONFIG_DIR, args.output)

    if not os.path.exists(csv_path):
        print(f'错误: 找不到 {csv_path}')
        sys.exit(1)

    print('=== 从数据回归相机参数 ===\n')
    print(f'数据目录: {data_dir}')
    print(f'输出文件: {calib_path}\n')

    print('步骤 1: 加载数据并检测杯子像素坐标...')
    data = load_data(data_dir, csv_path)

    if len(data) < 10:
        print(f'错误: 有效数据不足 ({len(data)} 组)，至少需要 10 组')
        sys.exit(1)

    print(f'\n步骤 2: 回归相机参数...')
    calib = calibrate(data)

    print(f'\n步骤 3: 保存标定结果...')
    save_calibration(calib, calib_path)

    print('\n完成！')


if __name__ == '__main__':
    main()
