"""Shared hand-landmark preprocessing for training and live recognition."""

import numpy as np


LANDMARK_COUNT = 21
COORDINATE_COUNT = 3
FEATURE_COUNT = LANDMARK_COUNT * COORDINATE_COUNT
SCALE_LANDMARK_INDEX = 9  # Base of the middle finger
MIN_SCALE = 1e-6


def normalize_landmarks(landmarks):
    """Center one hand on the wrist and scale it by its palm size."""
    points = np.asarray(landmarks, dtype=np.float32).reshape(
        LANDMARK_COUNT, COORDINATE_COUNT
    )
    centered = points - points[0]
    scale = np.linalg.norm(centered[SCALE_LANDMARK_INDEX, :2])
    if scale < MIN_SCALE:
        scale = 1.0
    return (centered / scale).reshape(FEATURE_COUNT)


def normalize_dataset(features):
    """Normalize rows of flattened MediaPipe landmarks."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT:
        raise ValueError(
            f"Expected a 2D array with {FEATURE_COUNT} features per row; "
            f"received shape {values.shape}."
        )

    points = values.reshape(-1, LANDMARK_COUNT, COORDINATE_COUNT)
    centered = points - points[:, :1, :]
    scales = np.linalg.norm(
        centered[:, SCALE_LANDMARK_INDEX, :2], axis=1
    )
    scales = np.where(scales < MIN_SCALE, 1.0, scales)
    return (centered / scales[:, None, None]).reshape(-1, FEATURE_COUNT)
