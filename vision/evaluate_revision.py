"""Session-level vision evaluation for the paper revision.

The second ice-cup capture session is used only to estimate the material offset.
The third session is then evaluated without retuning.  The script also reports
the legacy hard-coded offset to make its regression visible.
"""

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np


VISION_DIR = os.path.dirname(os.path.abspath(__file__))
DETECTOR_DIR = os.path.join(VISION_DIR, 'cup_detector')
if DETECTOR_DIR not in sys.path:
    sys.path.insert(0, DETECTOR_DIR)

from detector import CupDetector, DualCupDetector


DATA_ROOT = os.path.join(VISION_DIR, 'create_positon_img_data')
HOT_SESSION = os.path.join(DATA_ROOT, 'data_1773569844.4680681')
ICE_CALIBRATION_SESSION = os.path.join(
    DATA_ROOT, 'data_1774197614.6753004')
ICE_TEST_SESSION = os.path.join(DATA_ROOT, 'data_1774243632.0999305')
ARTIFACT_DIR = os.path.join(VISION_DIR, 'artifacts', 'revision')


class BboxCenterDetector(CupDetector):
    def _refine_center(self, img, bbox):
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def load_rows(session_dir):
    with open(os.path.join(session_dir, 'mapping.csv'),
              encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def read_pair(session_dir, row):
    left = cv2.imread(os.path.join(
        session_dir, os.path.basename(row['left_image'])))
    right = cv2.imread(os.path.join(
        session_dir, os.path.basename(row['right_image'])))
    ground_truth = np.asarray([
        float(row['pos_x']), float(row['pos_y']), float(row['pos_z'])])
    return left, right, ground_truth


def bootstrap_ci(values, seed=20260719, samples=2000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(
        values, size=(samples, len(values)), replace=True), axis=1)
    return [float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975))]


def evaluate_localization(detector, session_dir, include_samples=True):
    samples = []
    for index, row in enumerate(load_rows(session_dir)):
        left, right, ground_truth = read_pair(session_dir, row)
        detection = detector.detect(left, right)
        if detection is None:
            samples.append({'index': index, 'detected': False})
            continue
        prediction = np.asarray(detection.position, dtype=float)
        error_vector = prediction - ground_truth
        samples.append({
            'index': index,
            'detected': True,
            'prediction_m': prediction.tolist(),
            'ground_truth_m': ground_truth.tolist(),
            'error_vector_mm': (error_vector * 1000.0).tolist(),
            'error_mm': float(np.linalg.norm(error_vector) * 1000.0),
        })

    errors = [sample['error_mm'] for sample in samples
              if sample['detected']]
    vectors = np.asarray([
        sample['error_vector_mm'] for sample in samples
        if sample['detected']], dtype=float)
    summary = {
        'n': len(samples),
        'detected': len(errors),
        'detection_rate': len(errors) / max(len(samples), 1),
        'mean_error_mm': float(np.mean(errors)) if errors else None,
        'median_error_mm': float(np.median(errors)) if errors else None,
        'std_error_mm': (float(np.std(errors, ddof=1))
                         if len(errors) > 1 else 0.0),
        'max_error_mm': float(np.max(errors)) if errors else None,
        'mean_error_ci95_mm': bootstrap_ci(errors),
        'mean_axis_error_mm': (np.mean(vectors, axis=0).tolist()
                               if len(vectors) else None),
    }
    if include_samples:
        summary['samples'] = samples
    return summary


def estimate_ice_offset(session_dir):
    detector = CupDetector('ice')
    detector._x_offset = 0.0
    residuals = []
    for row in load_rows(session_dir):
        left, right, ground_truth = read_pair(session_dir, row)
        detection = detector.detect(left, right)
        if detection is not None:
            residuals.append(
                ground_truth[0] - float(detection.position[0]))
    return {
        'offset_m': float(np.median(residuals)),
        'mean_offset_m': float(np.mean(residuals)),
        'n': len(residuals),
    }


def top_confidence(detector, image):
    result = detector._yolo_detect(image)
    return float(result[1]) if result is not None else 0.0


def evaluate_type_voting():
    hot_detector = CupDetector('hot')
    ice_detector = CupDetector('ice')
    hot_voter = DualCupDetector('hot')
    ice_voter = DualCupDetector('ice')
    samples = []
    for label, session_dir, role in (
            ('hot', HOT_SESSION, 'calibration_hot_session'),
            ('ice', ICE_CALIBRATION_SESSION, 'calibration_ice_session'),
            ('ice', ICE_TEST_SESSION, 'held_out_ice_session')):
        for index, row in enumerate(load_rows(session_dir)):
            left, _right, _ground_truth = read_pair(session_dir, row)
            hot_conf = top_confidence(hot_detector, left)
            ice_conf = top_confidence(ice_detector, left)
            raw_prediction = 'hot' if hot_conf >= ice_conf else 'ice'
            hot_scores = hot_voter.score_left(left)
            ice_scores = ice_voter.score_left(left)
            hot_evidence = (hot_scores[0]['evidence']
                            if hot_scores else 0.0)
            ice_evidence = (ice_scores[0]['evidence']
                            if ice_scores else 0.0)
            fused_prediction = (
                'hot' if hot_evidence >= ice_evidence else 'ice')
            samples.append({
                'label': label,
                'raw_prediction': raw_prediction,
                'raw_correct': raw_prediction == label,
                'fused_prediction': fused_prediction,
                'fused_correct': fused_prediction == label,
                'hot_confidence': hot_conf,
                'ice_confidence': ice_conf,
                'hot_evidence': hot_evidence,
                'ice_evidence': ice_evidence,
                'role': role,
                'index': index,
            })

    def summarize(method, roles):
        selected = [sample for sample in samples if sample['role'] in roles]
        prediction_key = f'{method}_prediction'
        return {
            'n': len(selected),
            'accuracy': sum(
                sample[prediction_key] == sample['label']
                for sample in selected) / max(len(selected), 1),
            'confusion': {
                'hot_as_hot': sum(
                    s['label'] == 'hot' and s[prediction_key] == 'hot'
                    for s in selected),
                'hot_as_ice': sum(
                    s['label'] == 'hot' and s[prediction_key] == 'ice'
                    for s in selected),
                'ice_as_ice': sum(
                    s['label'] == 'ice' and s[prediction_key] == 'ice'
                    for s in selected),
                'ice_as_hot': sum(
                    s['label'] == 'ice' and s[prediction_key] == 'hot'
                    for s in selected),
            },
        }

    calibration_roles = {
        'calibration_hot_session', 'calibration_ice_session'}
    held_out_roles = {'held_out_ice_session'}
    return {
        'raw_confidence_comparison': {
            'calibration': summarize('raw', calibration_roles),
            'held_out_ice': summarize('raw', held_out_roles),
        },
        'calibrated_dual_evidence': {
            'calibration': summarize('fused', calibration_roles),
            'held_out_ice': summarize('fused', held_out_roles),
        },
        'provenance_note': (
            'Model scales and HSV material ranges use the first hot session '
            'and the second ice session. The third ice session is held out. '
            'A second independent hot-cup session is still required.'),
        'samples': samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--output',
        default=os.path.join(ARTIFACT_DIR, 'vision_session_evaluation.json'),
        help='Path for the JSON evaluation report.')
    args = parser.parse_args()

    offset = estimate_ice_offset(ICE_CALIBRATION_SESSION)

    bbox_no_offset = BboxCenterDetector('ice')
    bbox_no_offset._x_offset = 0.0
    contour_no_offset = CupDetector('ice')
    contour_no_offset._x_offset = 0.0
    contour_legacy = CupDetector('ice')
    contour_legacy._x_offset = -0.12
    contour_calibrated = CupDetector('ice')
    contour_calibrated._x_offset = offset['offset_m']
    dual_evidence = DualCupDetector('ice')
    dual_evidence._target._x_offset = offset['offset_m']

    results = {
        'metadata': {
            'evidence_type': 'session_level_evaluation',
            'offset_calibration_session': os.path.basename(
                ICE_CALIBRATION_SESSION),
            'held_out_ice_session': os.path.basename(ICE_TEST_SESSION),
            'legacy_offset_m': -0.12,
            'calibrated_offset': offset,
        },
        'ice_held_out_localization': {
            'bbox_center_no_offset': evaluate_localization(
                bbox_no_offset, ICE_TEST_SESSION),
            'contour_no_offset': evaluate_localization(
                contour_no_offset, ICE_TEST_SESSION),
            'contour_legacy_offset': evaluate_localization(
                contour_legacy, ICE_TEST_SESSION),
            'contour_calibrated_offset': evaluate_localization(
                contour_calibrated, ICE_TEST_SESSION),
            'dual_evidence_calibrated_offset': evaluate_localization(
                dual_evidence, ICE_TEST_SESSION),
        },
        'hot_available_session_localization': evaluate_localization(
            CupDetector('hot'), HOT_SESSION),
        'type_voting': evaluate_type_voting(),
    }

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=2, ensure_ascii=True)

    compact = {
        'metadata': results['metadata'],
        'ice_held_out_localization': {
            name: {key: value for key, value in metrics.items()
                   if key != 'samples'}
            for name, metrics in results['ice_held_out_localization'].items()
        },
        'hot_available_session_localization': {
            key: value
            for key, value in results['hot_available_session_localization'].items()
            if key != 'samples'
        },
        'type_voting': {
            key: value for key, value in results['type_voting'].items()
            if key != 'samples'
        },
    }
    print(json.dumps(compact, indent=2))
    print(f'Evaluation written to {output_path}')


if __name__ == '__main__':
    main()
