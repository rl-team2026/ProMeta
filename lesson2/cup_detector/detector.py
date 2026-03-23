"""
CupDetector — 双目杯子检测与3D定位

生产环境部署模块，输入左右目图像，输出杯子的三维世界坐标。
使用 YOLO 粗定位 + 轮廓精修，结合双目视差三角测量。

依赖: opencv-python, numpy, onnxruntime

用法:
    from cup_detector import CupDetector

    detector = CupDetector()
    result = detector.detect(left_img, right_img)
    if result is not None:
        print(result.position)   # (x, y, z)
"""

import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIG_DIR = os.path.join(_DIR, 'config')

# 杯子类型注册表：名称 → (onnx模型, 标定文件, 默认置信度阈值, x方向补偿量)
CUP_TYPES = {
    'hot': ('coffe_cup_hot.onnx', 'stereo_calib.yaml', 0.25, 0.0),
    'ice': ('coffee_cpu_ice.onnx', 'stereo_calib_ice.yaml', 0.05, -0.07),
}
DEFAULT_CUP_TYPE = 'hot'


@dataclass
class CupDetection:
    """杯子检测结果"""
    position: tuple[float, float, float]      # (x, y, z) 世界坐标，单位: 米
    camera_position: tuple[float, float, float]  # (x, y, z) 相机坐标系
    left_pixel: tuple[float, float]            # 左目像素坐标
    right_pixel: tuple[float, float]           # 右目像素坐标
    disparity: float                           # 视差 (像素)
    bbox: tuple[int, int, int, int]            # 左目检测框 (x1, y1, x2, y2)
    confidence: float                          # YOLO 置信度


class CupDetector:
    """
    双目杯子检测器。

    参数:
        cup_type:   杯子类型名称（如 'hot', 'ice'），从 CUP_TYPES 注册表加载
        onnx_path:  YOLOv8 ONNX 模型路径（指定后忽略 cup_type 的模型配置）
        calib_path: 双目标定文件路径（指定后忽略 cup_type 的标定配置）
        conf_threshold: YOLO 置信度阈值
    """

    def __init__(self, cup_type=None, onnx_path=None, calib_path=None,
                 conf_threshold=None):
        cup_type = cup_type or DEFAULT_CUP_TYPE
        if cup_type not in CUP_TYPES:
            raise ValueError(
                f'未知杯子类型: {cup_type}，可选: {list(CUP_TYPES.keys())}')

        default_onnx, default_calib, default_conf, x_offset = CUP_TYPES[cup_type]
        self._x_offset = x_offset
        conf_threshold = conf_threshold if conf_threshold is not None else default_conf
        onnx_path = onnx_path or os.path.join(_CONFIG_DIR, default_onnx)
        calib_path = calib_path or os.path.join(_CONFIG_DIR, default_calib)

        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f'ONNX 模型不存在: {onnx_path}')
        if not os.path.exists(calib_path):
            raise FileNotFoundError(f'标定文件不存在: {calib_path}')

        # YOLO 模型
        self._session = ort.InferenceSession(
            onnx_path, providers=['CPUExecutionProvider']
        )
        self._input_name = self._session.get_inputs()[0].name
        self._input_size = self._session.get_inputs()[0].shape[2]
        self._conf_threshold = conf_threshold

        # 标定参数
        fs = cv2.FileStorage(calib_path, cv2.FILE_STORAGE_READ)
        self._R = fs.getNode('R').mat()
        self._t = fs.getNode('t').mat().flatten()
        self._fx = fs.getNode('fx').real()
        self._fy = fs.getNode('fy').real()
        self._cx = fs.getNode('cx').real()
        self._cy = fs.getNode('cy').real()
        self._baseline = fs.getNode('baseline').real()
        fs.release()

        self._R_inv = np.linalg.inv(self._R)

    def detect(self, left_img: np.ndarray, right_img: np.ndarray):
        """
        检测杯子并返回3D坐标。

        参数:
            left_img:  左目图像 (BGR, np.ndarray)
            right_img: 右目图像 (BGR, np.ndarray)

        返回:
            CupDetection 对象，未检测到返回 None
        """
        if left_img is None or right_img is None:
            raise ValueError('输入图像不能为 None，请检查图片路径')

        # 左目检测
        left_det = self._detect_single(left_img)
        if left_det is None:
            return None
        u_l, v_l, bbox, conf = left_det

        # 右目检测
        right_det = self._detect_single(right_img)
        if right_det is None:
            return None
        u_r, v_r, _, _ = right_det

        # 视差
        disparity = u_l - u_r
        if disparity <= 0:
            return None

        # 三角测量
        Z = self._fx * self._baseline / disparity
        X = (u_l - self._cx) * Z / self._fx
        Y = (v_l - self._cy) * Z / self._fy
        cam_pos = np.array([X, Y, Z])

        # 相机坐标 → 世界坐标
        world_pos = self._R_inv @ (cam_pos - self._t)
        world_pos[0] += self._x_offset  # 杯子类型 X 方向补偿

        return CupDetection(
            position=tuple(world_pos),
            camera_position=tuple(cam_pos),
            left_pixel=(u_l, v_l),
            right_pixel=(u_r, v_r),
            disparity=disparity,
            bbox=bbox,
            confidence=conf,
        )

    def _detect_single(self, img):
        """单张图像检测: YOLO 粗定位 + 轮廓精修"""
        bbox_conf = self._yolo_detect(img)
        if bbox_conf is None:
            return None
        bbox, conf = bbox_conf
        u, v = self._refine_center(img, bbox)
        return u, v, bbox, conf

    def _yolo_detect(self, img):
        """YOLO 检测，返回 ((x1,y1,x2,y2), confidence)"""
        h, w = img.shape[:2]
        blob = cv2.resize(img, (self._input_size, self._input_size))
        blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis]

        outputs = self._session.run(None, {self._input_name: blob})[0]
        preds = outputs[0].T

        best_box, best_conf = None, 0.0
        for pred in preds:
            conf = float(pred[4:].max())
            if conf > best_conf and conf >= self._conf_threshold:
                best_conf = conf
                best_box = pred[:4]

        if best_box is None:
            return None

        cx, cy, bw, bh = best_box
        s = self._input_size
        x1 = max(0, int((cx - bw / 2) / s * w))
        y1 = max(0, int((cy - bh / 2) / s * h))
        x2 = min(w, int((cx + bw / 2) / s * w))
        y2 = min(h, int((cy + bh / 2) / s * h))

        return (x1, y1, x2, y2), best_conf

    def _refine_center(self, img, bbox):
        """在 bbox 区域内用轮廓质心精修中心"""
        x1, y1, x2, y2 = bbox
        pad = 5
        h, w = img.shape[:2]
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)

        roi = img[ry1:ry2, rx1:rx2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) > 30]

        if valid:
            best = max(valid, key=cv2.contourArea)
            M = cv2.moments(best)
            if M['m00'] > 0:
                return M['m10'] / M['m00'] + rx1, M['m01'] / M['m00'] + ry1

        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
