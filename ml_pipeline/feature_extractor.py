"""Shared MediaPipe FaceLandmarker feature extractor for training and inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

EMOTION_LABELS: list[str] = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

EMOTION_TR: dict[str, str] = {
    "angry": "Öfkeli",
    "disgust": "İğrenmiş",
    "fear": "Korkmuş",
    "happy": "Mutlu",
    "sad": "Üzgün",
    "surprise": "Şaşkın",
    "neutral": "Nötr",
}

EMOTION_EMOJI: dict[str, str] = {
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "happy": "😄",
    "sad": "😢",
    "surprise": "😲",
    "neutral": "😐",
}

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

BLENDSHAPE_KEYS: list[str] = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawOpen",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthStretchLeft",
    "mouthStretchRight",
    "noseSneerLeft",
    "noseSneerRight",
]

GEOMETRIC_FEATURES: list[str] = [
    "left_eye_aspect_ratio",
    "right_eye_aspect_ratio",
    "left_brow_height",
    "right_brow_height",
    "brow_inner_distance",
    "brow_slope_left",
    "brow_slope_right",
    "mouth_aspect_ratio",
    "mouth_width_ratio",
    "mouth_open_ratio",
    "lip_corner_pull_left",
    "lip_corner_pull_right",
    "upper_lip_to_nose_ratio",
    "jaw_drop_ratio",
    "eye_brow_asymmetry",
    "mouth_asymmetry",
]

FEATURE_NAMES: list[str] = GEOMETRIC_FEATURES + [f"bs_{k}" for k in BLENDSHAPE_KEYS]
META_COLUMNS: list[str] = ["mean_brightness", "head_yaw_proxy"]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "face_landmarker.task"


def ensure_landmarker_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download MediaPipe FaceLandmarker float16 task bundle if missing."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(FACE_LANDMARKER_URL, timeout=60)
    resp.raise_for_status()
    model_path.write_bytes(resp.content)
    return model_path


def prepare_rgb_image(rgb_array: np.ndarray) -> np.ndarray:
    """Normalize image channels and scale/pad so BlazeFace detects tight FER faces and phone selfies."""
    if rgb_array.ndim == 2:
        rgb = cv2.cvtColor(rgb_array, cv2.COLOR_GRAY2RGB)
    elif rgb_array.shape[2] == 4:
        rgb = cv2.cvtColor(rgb_array, cv2.COLOR_RGBA2RGB)
    else:
        rgb = rgb_array

    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]

    # Small FER-2013 crops (48x48) need upscaling and border padding for reliable detection.
    if min(h, w) < 160:
        target = 256
        scale = target / float(min(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.copyMakeBorder(rgb, 32, 32, 32, 32, borderType=cv2.BORDER_REPLICATE)
    elif max(h, w) > 960:
        scale = 960.0 / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def create_landmarker(
    model_path: Path = DEFAULT_MODEL_PATH,
    min_confidence: float = 0.25,
):
    """Create a MediaPipe Tasks FaceLandmarker configured for single-image extraction."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    # Use model_asset_buffer instead of model_asset_path to avoid C++ failures on non-ASCII Windows paths (e.g. 'ı').
    model_bytes = Path(model_path).read_bytes()
    base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        min_face_detection_confidence=min_confidence,
        min_face_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
    )
    return vision.FaceLandmarker.create_from_options(options), mp


def _dist(p1: Any, p2: Any) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def _compute_geometry(lm: list[Any]) -> tuple[dict[str, float], float]:
    """Compute 16 IOD-normalized geometric features plus a head yaw proxy."""
    eps = 1e-6

    # Eye corners (subject's anatomical left/right in image coordinates)
    left_outer, left_inner = lm[33], lm[133]
    right_inner, right_outer = lm[362], lm[263]
    iod = max(_dist(left_outer, right_outer), eps)

    left_eye_width = max(_dist(left_outer, left_inner), eps)
    right_eye_width = max(_dist(right_outer, right_inner), eps)
    left_eye_open = (_dist(lm[159], lm[145]) + _dist(lm[160], lm[144])) / 2.0
    right_eye_open = (_dist(lm[386], lm[374]) + _dist(lm[387], lm[373])) / 2.0
    left_ear = left_eye_open / left_eye_width
    right_ear = right_eye_open / right_eye_width

    # Eyebrows relative to eye centers
    left_eye_cy = (lm[159].y + lm[145].y) / 2.0
    right_eye_cy = (lm[386].y + lm[374].y) / 2.0
    left_brow_height = (left_eye_cy - lm[105].y) / iod
    right_brow_height = (right_eye_cy - lm[334].y) / iod
    brow_inner_distance = _dist(lm[107], lm[336]) / iod

    # Brow slopes (inner -> outer vertical rise normalized by IOD)
    brow_slope_left = (lm[70].y - lm[107].y) / iod
    brow_slope_right = (lm[300].y - lm[336].y) / iod

    # Mouth metrics
    mouth_left, mouth_right = lm[61], lm[291]
    upper_inner, lower_inner = lm[13], lm[14]
    upper_outer, lower_outer = lm[0], lm[17]
    mouth_width = max(_dist(mouth_left, mouth_right), eps)
    mouth_open = _dist(upper_inner, lower_inner)
    mouth_aspect_ratio = mouth_open / mouth_width
    mouth_width_ratio = mouth_width / iod
    mouth_open_ratio = mouth_open / iod

    # Lip corner pull relative to mouth center line (positive => smile/upward)
    mouth_mid_y = (upper_inner.y + lower_inner.y) / 2.0
    lip_corner_pull_left = (mouth_mid_y - mouth_left.y) / iod
    lip_corner_pull_right = (mouth_mid_y - mouth_right.y) / iod

    # Nose-lip and jaw drop ratios
    nose_tip, nose_base, chin = lm[1], lm[2], lm[152]
    upper_lip_to_nose_ratio = _dist(nose_base, upper_outer) / iod
    jaw_drop_ratio = _dist(nose_tip, chin) / iod

    # Asymmetry signals
    eye_brow_asymmetry = abs(left_brow_height - right_brow_height)
    mouth_asymmetry = abs(lip_corner_pull_left - lip_corner_pull_right)

    # Non-feature subgroup metadata for Soru 3 error analysis
    mid_eye_x = (left_outer.x + right_outer.x) / 2.0
    head_yaw_proxy = abs(nose_tip.x - mid_eye_x) / iod

    geom = {
        "left_eye_aspect_ratio": float(left_ear),
        "right_eye_aspect_ratio": float(right_ear),
        "left_brow_height": float(left_brow_height),
        "right_brow_height": float(right_brow_height),
        "brow_inner_distance": float(brow_inner_distance),
        "brow_slope_left": float(brow_slope_left),
        "brow_slope_right": float(brow_slope_right),
        "mouth_aspect_ratio": float(mouth_aspect_ratio),
        "mouth_width_ratio": float(mouth_width_ratio),
        "mouth_open_ratio": float(mouth_open_ratio),
        "lip_corner_pull_left": float(lip_corner_pull_left),
        "lip_corner_pull_right": float(lip_corner_pull_right),
        "upper_lip_to_nose_ratio": float(upper_lip_to_nose_ratio),
        "jaw_drop_ratio": float(jaw_drop_ratio),
        "eye_brow_asymmetry": float(eye_brow_asymmetry),
        "mouth_asymmetry": float(mouth_asymmetry),
    }
    return geom, float(head_yaw_proxy)


def extract_features_from_rgb(
    landmarker: Any,
    mp_module: Any,
    rgb_array: np.ndarray,
) -> dict[str, Any] | None:
    """Run MediaPipe FaceLandmarker on an RGB image and return ordered features + metadata."""
    mean_brightness = float(np.mean(rgb_array))
    prepared = prepare_rgb_image(rgb_array)
    mp_image = mp_module.Image(image_format=mp_module.ImageFormat.SRGB, data=prepared)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None

    lm = result.face_landmarks[0]
    geom, head_yaw_proxy = _compute_geometry(lm)

    bs_map: dict[str, float] = {}
    if result.face_blendshapes:
        for cat in result.face_blendshapes[0]:
            bs_map[cat.category_name] = float(cat.score)

    feature_dict: dict[str, float] = dict(geom)
    for key in BLENDSHAPE_KEYS:
        feature_dict[f"bs_{key}"] = bs_map.get(key, float("nan"))

    features = [feature_dict[name] for name in FEATURE_NAMES]
    return {
        "features": features,
        "feature_dict": feature_dict,
        "mean_brightness": mean_brightness,
        "head_yaw_proxy": head_yaw_proxy,
    }
