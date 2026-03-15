"""
stereo_locator.py
双目立体定位核心模块。

给定左右目图像，使用 YOLO 检测杯子并计算其3D世界坐标。

流程:
    1. YOLO 检测杯子 → bbox 中心 (u_l, v_l)
    2. 右目也用 YOLO 检测 → (u_r, v_r)
    3. 计算视差 d = u_l - u_r
    4. 三角测量 → 相机坐标 (X_c, Y_c, Z_c)
    5. 坐标变换 → 世界坐标 (X_w, Y_w, Z_w)

用法:
    from stereo_locator import StereoLocator
    locator = StereoLocator('config/stereo_calib.yaml', '../config/cup_yolov8n.onnx')
    world_pos = locator.locate(left_img, right_img)
"""

import os

import cv2
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 默认 ONNX 模型路径
DEFAULT_ONNX_PATH = os.path.join(SCRIPT_DIR, '..', 'config', 'cup_yolov8n.onnx')


class StereoLocator:
    """双目杯子定位器（YOLO + 双目视差）"""

    def __init__(self, calib_path, onnx_path=None):
        """
        参数:
            calib_path: stereo_calib.yaml 路径
            onnx_path: YOLOv8 ONNX 模型路径，默认使用 lesson2/config/cup_yolov8n.onnx
        """
        # 加载标定参数
        if not os.path.exists(calib_path):
            raise FileNotFoundError(f'找不到标定文件: {calib_path}')

        fs = cv2.FileStorage(calib_path, cv2.FILE_STORAGE_READ)
        self.K_left = fs.getNode('camera_matrix_left').mat()
        self.K_right = fs.getNode('camera_matrix_right').mat()
        self.R = fs.getNode('R').mat()
        self.t = fs.getNode('t').mat().flatten()
        self.baseline = fs.getNode('baseline').real()
        self.fx = fs.getNode('fx').real()
        self.fy = fs.getNode('fy').real()
        self.cx = fs.getNode('cx').real()
        self.cy = fs.getNode('cy').real()
        fs.release()

        self.R_inv = np.linalg.inv(self.R)

        # 加载 YOLO ONNX 模型
        if onnx_path is None:
            onnx_path = DEFAULT_ONNX_PATH
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f'找不到 ONNX 模型: {onnx_path}')

        self.session = ort.InferenceSession(
            onnx_path, providers=['CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name
        # 从模型输入获取尺寸
        input_shape = self.session.get_inputs()[0].shape
        self.input_size = input_shape[2]  # 通常是 320
        self.conf_threshold = 0.25

    def _yolo_preprocess(self, image):
        """将 BGR 图像转为 YOLO 输入格式"""
        img = cv2.resize(image, (self.input_size, self.input_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return img.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)

    def _yolo_detect(self, img):
        """
        YOLO 粗检测，返回 bbox (x1, y1, x2, y2) 原图坐标。
        失败返回 None。
        """
        h, w = img.shape[:2]
        blob = self._yolo_preprocess(img)

        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = outputs[0].T  # (num_boxes, 5)

        best_box, best_conf = None, 0.0
        for pred in preds:
            scores = pred[4:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])
            if conf < self.conf_threshold:
                continue
            if conf > best_conf:
                best_conf = conf
                best_box = pred[:4]

        if best_box is None:
            return None

        box_cx, box_cy, box_w, box_h = best_box
        bw = box_w / self.input_size * w
        bh = box_h / self.input_size * h
        u = box_cx / self.input_size * w
        v = box_cy / self.input_size * h

        x1 = max(0, int(u - bw / 2))
        y1 = max(0, int(v - bh / 2))
        x2 = min(w, int(u + bw / 2))
        y2 = min(h, int(v + bh / 2))
        return x1, y1, x2, y2

    def _refine_center(self, img, bbox):
        """
        在 YOLO bbox 区域内用轮廓检测精修杯子中心（亚像素精度）。
        失败时回退到 bbox 几何中心。
        """
        x1, y1, x2, y2 = bbox
        # 适当扩大 ROI 区域
        pad = 5
        h, w = img.shape[:2]
        rx1 = max(0, x1 - pad)
        ry1 = max(0, y1 - pad)
        rx2 = min(w, x2 + pad)
        ry2 = min(h, y2 + pad)

        roi = img[ry1:ry2, rx1:rx2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        # 在 ROI 内找最大轮廓
        valid = [c for c in contours if cv2.contourArea(c) > 30]
        if not valid:
            # 回退到 bbox 中心
            return (x1 + x2) / 2.0, (y1 + y2) / 2.0

        best = max(valid, key=cv2.contourArea)
        M = cv2.moments(best)
        if M['m00'] == 0:
            return (x1 + x2) / 2.0, (y1 + y2) / 2.0

        # ROI 内的质心 → 原图坐标
        cx = M['m10'] / M['m00'] + rx1
        cy = M['m01'] / M['m00'] + ry1
        return cx, cy

    def detect_cup_pixel(self, img):
        """
        YOLO 粗定位 + 轮廓精修。

        返回:
            (u, v, bbox) 其中 bbox = (x1, y1, x2, y2)，失败返回 None
        """
        bbox = self._yolo_detect(img)
        if bbox is None:
            return None

        u, v = self._refine_center(img, bbox)
        return u, v, bbox

    def find_cup_in_right(self, right_img):
        """
        在右目图像中用 YOLO 检测杯子中心。
        返回 (u_r, v_r)，失败返回 None。
        """
        det = self.detect_cup_pixel(right_img)
        if det is None:
            return None
        return det[0], det[1]

    def pixel_to_camera(self, u, v, disparity):
        """像素坐标 + 视差 → 相机坐标"""
        if disparity <= 0:
            return None

        Z = self.fx * self.baseline / disparity
        X = (u - self.cx) * Z / self.fx
        Y = (v - self.cy) * Z / self.fy
        return np.array([X, Y, Z])

    def camera_to_world(self, point_cam):
        """相机坐标 → 世界坐标"""
        return self.R_inv @ (point_cam - self.t)

    def locate(self, left_img, right_img):
        """
        完整定位流程：输入左右目图像，输出杯子世界坐标。

        返回:
            dict with keys:
                'world': (X, Y, Z) 世界坐标
                'camera': (X, Y, Z) 相机坐标
                'left_uv': (u, v) 左目像素
                'right_uv': (u, v) 右目像素
                'disparity': 视差值
                'bbox': (x1, y1, x2, y2) 左目bbox
                'confidence': YOLO 置信度
            失败返回 None
        """
        # Step 1: YOLO 检测左目杯子
        det = self.detect_cup_pixel(left_img)
        if det is None:
            return None
        u_l, v_l, bbox = det

        # Step 2: YOLO 检测右目杯子
        match = self.find_cup_in_right(right_img)
        if match is None:
            return None
        u_r, v_r = match

        # Step 3: 计算视差
        disparity = u_l - u_r
        if disparity <= 0:
            return None

        # Step 4: 三角测量
        point_cam = self.pixel_to_camera(u_l, v_l, disparity)
        if point_cam is None:
            return None

        # Step 5: 坐标变换
        point_world = self.camera_to_world(point_cam)

        return {
            'world': point_world,
            'camera': point_cam,
            'left_uv': (u_l, v_l),
            'right_uv': (u_r, v_r),
            'disparity': disparity,
            'bbox': bbox,
        }


def main():
    """简单测试"""
    import csv
    import sys

    calib_path = os.path.join(SCRIPT_DIR, 'config', 'stereo_calib.yaml')
    if not os.path.exists(calib_path):
        print('请先运行 calibrate_from_data.py 生成标定文件')
        sys.exit(1)

    locator = StereoLocator(calib_path)

    # 用第一张图测试
    data_dir = os.path.join(
        SCRIPT_DIR, '..', 'create_positon_img_data', 'data_1773569844.4680681'
    )
    csv_path = os.path.join(data_dir, 'mapping.csv')
    with open(csv_path) as f:
        row = next(csv.DictReader(f))

    left_name = os.path.basename(row['left_image'])
    right_name = os.path.basename(row['right_image'])
    left_img = cv2.imread(os.path.join(data_dir, left_name))
    right_img = cv2.imread(os.path.join(data_dir, right_name))

    if left_img is None or right_img is None:
        print('找不到测试图片')
        sys.exit(1)

    gt = (float(row['pos_x']), float(row['pos_y']), float(row['pos_z']))
    result = locator.locate(left_img, right_img)
    if result is None:
        print('定位失败')
    else:
        w = result['world']
        err = np.sqrt(sum((a - b) ** 2 for a, b in zip(w, gt)))
        print(f'YOLO 检测 + 双目定位:')
        print(f'  预测坐标: x={w[0]:.4f}, y={w[1]:.4f}, z={w[2]:.4f}')
        print(f'  真实坐标: x={gt[0]:.4f}, y={gt[1]:.4f}, z={gt[2]:.4f}')
        print(f'  误差: {err * 100:.2f} cm')
        print(f'  视差: {result["disparity"]:.1f}')
        print(f'  左目像素: ({result["left_uv"][0]:.1f}, {result["left_uv"][1]:.1f})')
        print(f'  右目像素: ({result["right_uv"][0]:.1f}, {result["right_uv"][1]:.1f})')


if __name__ == '__main__':
    main()
