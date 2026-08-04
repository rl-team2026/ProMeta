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

import json
import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIG_DIR = os.path.join(_DIR, 'config')

# 杯子类型注册表：名称 → (onnx模型, 标定文件, 默认置信度阈值, x方向补偿量)
# 固定的材质偏移不能跨采集场景泛化；任何补偿都应由当前标定集估计。
CUP_TYPES = {
    'hot': ('coffe_cup_hot.onnx', 'stereo_calib.yaml', 0.25, 0.0),
    'ice': ('coffee_cpu_ice.onnx', 'stereo_calib_ice.yaml', 0.05, 0.0),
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
        """YOLO 检测，返回置信度最高的 ((x1,y1,x2,y2), confidence)"""
        results = self._yolo_detect_all(img)
        if not results:
            return None
        return results[0]

    def _yolo_detect_all(self, img):
        """YOLO 检测，返回所有超过阈值的结果，按置信度降序。"""
        h, w = img.shape[:2]
        blob = cv2.resize(img, (self._input_size, self._input_size))
        blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis]

        outputs = self._session.run(None, {self._input_name: blob})[0]
        preds = outputs[0].T

        results = []
        for pred in preds:
            conf = float(pred[4:].max())
            if conf >= self._conf_threshold:
                cx, cy, bw, bh = pred[:4]
                s = self._input_size
                x1 = max(0, int((cx - bw / 2) / s * w))
                y1 = max(0, int((cy - bh / 2) / s * h))
                x2 = min(w, int((cx + bw / 2) / s * w))
                y2 = min(h, int((cy + bh / 2) / s * h))
                results.append(((x1, y1, x2, y2), conf))

        # NMS: 去除重叠的检测框（IoU > 0.5 只保留最高置信度）
        results.sort(key=lambda x: -x[1])
        filtered = []
        for bbox, conf in results:
            overlap = False
            for kept_bbox, _ in filtered:
                if self._iou(bbox, kept_bbox) > 0.5:
                    overlap = True
                    break
            if not overlap:
                filtered.append((bbox, conf))

        return filtered

    @staticmethod
    def _iou(a, b):
        """计算两个 bbox 的 IoU。"""
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0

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


class DualCupDetector:
    """
    双模型投票检测器。

    同时加载目标类型和其他类型的模型，并融合经过标定的模型响应与
    材质外观证据。检测器置信度先按各自正样本标定尺度归一化，避免
    将两个独立单类检测器的原始置信度直接比较。

    用法:
        detector = DualCupDetector(cup_type='hot')
        result = detector.detect(left_img, right_img)
    """

    # 两个 bbox 中心距离小于此值（像素）视为同一目标
    MATCH_DISTANCE = 40

    def __init__(self, cup_type):
        if cup_type not in CUP_TYPES:
            raise ValueError(f'未知杯子类型: {cup_type}，可选: {list(CUP_TYPES.keys())}')

        self._cup_type = cup_type
        self._target = CupDetector(cup_type=cup_type)

        config_path = os.path.join(_CONFIG_DIR, 'type_evidence.json')
        with open(config_path, encoding='utf-8') as handle:
            self._evidence_config = json.load(handle)

        # 加载所有其他类型的模型作为排除器
        self._others = []
        for other_type in CUP_TYPES:
            if other_type != cup_type:
                self._others.append((
                    other_type, CupDetector(cup_type=other_type)))

    @staticmethod
    def _bbox_center(bbox):
        return ((bbox[0] + bbox[2]) / 2.0,
                (bbox[1] + bbox[3]) / 2.0)

    def _collect_candidates(self, image):
        """Merge detections from all models at matched image locations."""
        raw = [
            (bbox, self._cup_type, conf)
            for bbox, conf in self._target._yolo_detect_all(image)
        ]
        for cup_type, detector in self._others:
            raw.extend(
                (bbox, cup_type, conf)
                for bbox, conf in detector._yolo_detect_all(image)
            )

        groups = []
        for bbox, cup_type, conf in sorted(
                raw, key=lambda item: -item[2]):
            cx, cy = self._bbox_center(bbox)
            matched = None
            for group in groups:
                gcx, gcy = self._bbox_center(group['bbox'])
                if ((cx - gcx) ** 2 + (cy - gcy) ** 2) ** 0.5 \
                        < self.MATCH_DISTANCE:
                    matched = group
                    break
            if matched is None:
                matched = {'bbox': bbox, 'confidences': {}}
                groups.append(matched)
            matched['confidences'][cup_type] = max(
                conf, matched['confidences'].get(cup_type, 0.0))
        return groups

    def _material_support(self, image, bbox):
        """Return hot/ice support from saturated brown and blue pixels."""
        x1, y1, x2, y2 = bbox
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return {'hot': 0.5, 'ice': 0.5}

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        cfg = self._evidence_config['hsv']
        hue, saturation, value = cv2.split(hsv)
        valid = (
            (saturation >= cfg['minimum_saturation'])
            & (value >= cfg['minimum_value'])
            & (value <= cfg['maximum_value'])
        )
        brown = valid & (hue >= cfg['brown_hue'][0]) \
            & (hue <= cfg['brown_hue'][1])
        blue = valid & (hue >= cfg['blue_hue'][0]) \
            & (hue <= cfg['blue_hue'][1])
        brown_count = float(np.count_nonzero(brown))
        blue_count = float(np.count_nonzero(blue))
        total = brown_count + blue_count
        if total == 0:
            return {'hot': 0.5, 'ice': 0.5}
        return {'hot': brown_count / total, 'ice': blue_count / total}

    def score_left(self, image):
        """Score target-type candidates in one image without triangulation."""
        if image is None:
            raise ValueError('输入图像不能为 None')

        scales = self._evidence_config['confidence_scale']
        model_weight = float(self._evidence_config['model_weight'])
        scores = []
        for candidate in self._collect_candidates(image):
            confidences = candidate['confidences']
            target_conf = confidences.get(self._cup_type, 0.0)
            target_norm = min(
                target_conf / max(float(scales[self._cup_type]), 1e-6),
                1.5,
            )
            other_norm = max((
                min(conf / max(float(scales[cup_type]), 1e-6), 1.5)
                for cup_type, conf in confidences.items()
                if cup_type != self._cup_type
            ), default=0.0)
            model_support = target_norm / max(
                target_norm + other_norm, 1e-6)
            material_support = self._material_support(
                image, candidate['bbox'])[self._cup_type]
            evidence = (model_weight * model_support
                        + (1.0 - model_weight) * material_support)
            scores.append({
                'bbox': candidate['bbox'],
                'target_confidence': target_conf,
                'other_confidence': max((
                    conf for cup_type, conf in confidences.items()
                    if cup_type != self._cup_type
                ), default=0.0),
                'model_support': model_support,
                'material_support': material_support,
                'evidence': evidence,
            })
        return sorted(scores, key=lambda item: -item['evidence'])

    def detect(self, left_img, right_img):
        """
        双模型投票检测。

        1. 合并目标模型与对比模型的候选框
        2. 按标定尺度归一化两个模型在同一位置的响应
        3. 融合模型支持度与材质外观支持度
        4. 对证据充分的最佳候选执行双目定位
        """
        if left_img is None or right_img is None:
            raise ValueError('输入图像不能为 None')

        scored = self.score_left(left_img)
        if not scored:
            return None
        best = scored[0]
        if best['evidence'] < self._evidence_config['minimum_evidence']:
            return None
        best_bbox = best['bbox']
        best_conf = best['target_confidence']

        # 用目标模型完成完整检测（轮廓精修 + 双目定位）
        u_l, v_l = self._target._refine_center(left_img, best_bbox)

        # 右目检测: 在所有结果中找与左目 v 坐标最接近的（同一水平线）
        right_candidates = self._collect_candidates(right_img)
        if not right_candidates:
            return None

        best_right = None
        best_v_diff = float('inf')
        for candidate in right_candidates:
            r_bbox = candidate['bbox']
            r_u, r_v = self._target._refine_center(right_img, r_bbox)
            # 视差必须为正（右目像素 < 左目像素）且 v 坐标接近
            v_diff = abs(r_v - v_l)
            if r_u < u_l and v_diff < best_v_diff:
                best_v_diff = v_diff
                best_right = (r_u, r_v)

        if best_right is None:
            return None
        u_r, v_r = best_right

        # 视差 + 三角测量
        disparity = u_l - u_r
        if disparity <= 0:
            return None

        t = self._target
        Z = t._fx * t._baseline / disparity
        X = (u_l - t._cx) * Z / t._fx
        Y = (v_l - t._cy) * Z / t._fy
        cam_pos = np.array([X, Y, Z])

        world_pos = t._R_inv @ (cam_pos - t._t)
        world_pos[0] += t._x_offset

        return CupDetection(
            position=tuple(world_pos),
            camera_position=tuple(cam_pos),
            left_pixel=(u_l, v_l),
            right_pixel=(u_r, v_r),
            disparity=disparity,
            bbox=best_bbox,
            confidence=best_conf,
        )
