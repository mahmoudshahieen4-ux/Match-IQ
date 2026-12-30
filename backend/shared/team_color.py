import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def crop_descriptor(crop: np.ndarray) -> np.ndarray:
    if crop is None or crop.size == 0:
        return np.zeros((16 * 8 * 4 + 6,), dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [16, 8, 4],
        [0, 180, 0, 256, 0, 256],
    )
    hist = hist.reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm > 0:
        hist /= norm
    median_hsv = np.median(hsv.reshape(-1, 3), axis=0)
    std_hsv = np.std(hsv.reshape(-1, 3), axis=0)
    median_stats = np.concatenate([
        median_hsv / np.array([180.0, 256.0, 256.0], dtype=np.float32),
        std_hsv / np.array([180.0, 256.0, 256.0], dtype=np.float32),
    ])
    return np.concatenate([hist, median_stats.astype(np.float32)])


def read_descriptor(crop_path: str | Path) -> np.ndarray:
    crop = cv2.imread(str(crop_path))
    return crop_descriptor(crop)


def descriptor_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def weighted_track_descriptor(
    descriptors: list[np.ndarray],
    weights: list[float],
) -> np.ndarray:
    if not descriptors:
        return np.zeros((16 * 8 * 4 + 6,), dtype=np.float32)
    normalized_weights = np.asarray(weights, dtype=np.float32)
    if (
        len(normalized_weights) != len(descriptors)
        or not np.isfinite(normalized_weights).all()
        or np.any(normalized_weights < 0)
        or float(normalized_weights.sum()) <= 0
    ):
        raise ValueError("Track descriptor weights must be finite, non-negative, and nonzero")
    if len(descriptors) == 1:
        return descriptors[0]
    matrix = np.stack(descriptors).astype(np.float32)
    order = np.argsort(matrix, axis=0)
    sorted_values = np.take_along_axis(matrix, order, axis=0)
    sorted_weights = np.take_along_axis(
        np.broadcast_to(normalized_weights[:, None], matrix.shape),
        order,
        axis=0,
    )
    cumulative_weights = np.cumsum(sorted_weights, axis=0)
    median_indices = np.argmax(
        cumulative_weights >= normalized_weights.sum() / 2,
        axis=0,
    )
    result = np.take_along_axis(
        sorted_values,
        median_indices[None, :],
        axis=0,
    )[0]
    norm = float(np.linalg.norm(result))
    if norm > 0:
        result /= norm
    return result


