"""FastAPI service serving ONNX emotion inference and a 2-screen Turkish mobile PWA."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.feature_extractor import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    EMOTION_EMOJI,
    EMOTION_LABELS,
    EMOTION_TR,
    FEATURE_NAMES,
    create_landmarker,
    extract_features_from_rgb,
)

ARTIFACTS_DIR = PROJECT_ROOT / "ml_pipeline" / "artifacts"
ONNX_PATH = ARTIFACTS_DIR / "model.onnx"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
LIMITATIONS_PATH = ARTIFACTS_DIR / "limitations.json"
EXTRACTION_SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "extraction_summary.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
LOW_CONFIDENCE_THRESHOLD = 0.45

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

_state: dict[str, Any] = {
    "session": None,
    "input_name": None,
    "landmarker": None,
    "mp": None,
    "lock": threading.Lock(),
    "model_card": None,
}


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _build_model_card() -> dict[str, Any]:
    metrics = _read_json_if_exists(METRICS_PATH)
    limitations = _read_json_if_exists(LIMITATIONS_PATH)
    extraction = _read_json_if_exists(EXTRACTION_SUMMARY_PATH)

    exported_name = metrics.get("exported_model", "Bilinmiyor")
    exported_cv = metrics.get("models", {}).get(exported_name, {})
    exported_test = metrics.get("test_evaluations", {}).get(exported_name, {})
    dummy_mf_test = metrics.get("test_evaluations", {}).get("Dummy (most_frequent)", {})
    dummy_st_test = metrics.get("test_evaluations", {}).get("Dummy (stratified)", {})

    model_rows = []
    for m_name, m_data in metrics.get("models", {}).items():
        te = metrics.get("test_evaluations", {}).get(m_name, {})
        model_rows.append(
            {
                "name": m_name,
                "is_exported": m_name == exported_name,
                "cv_f1_mean": m_data.get("cv_f1_macro_mean"),
                "cv_f1_std": m_data.get("cv_f1_macro_std"),
                "cv_acc_mean": m_data.get("cv_accuracy_mean"),
                "cv_acc_std": m_data.get("cv_accuracy_std"),
                "test_f1": te.get("f1_macro"),
                "test_acc": te.get("accuracy"),
                "train_time_sec": m_data.get("train_time_sec"),
            }
        )

    return {
        "title": "Duygu Tanıma ML — Model Kartı",
        "purpose": (
            "Tekil yüz fotoğraflarından 7 temel duygu sınıfını (Öfkeli, İğrenmiş, Korkmuş, "
            "Mutlu, Üzgün, Şaşkın, Nötr) tahmin eden eğitim amaçlı mobil web uygulaması. "
            "Ağır CNN yerine MediaPipe yüz noktası/blendshape öznitelikleri + klasik ML (ONNX) "
            "hibrit yaklaşımını kullanır."
        ),
        "runtime": {
            "mode": "Çevrimiçi API (Render / Yerel Wi-Fi) + ONNX CPU Çıkarımı",
            "exported_model": exported_name,
            "onnx_size_kb": metrics.get("onnx_export", {}).get("onnx_size_kb"),
            "feature_count": metrics.get("num_features", len(FEATURE_NAMES)),
            "cv_protocol": metrics.get("cv_protocol", "StratifiedKFold(n_splits=5)"),
            "selection_metric": "Macro F1 (sınıf dengesizliği nedeniyle ana ölçüt)",
            "python_version": metrics.get("environment", {}).get("python_version"),
            "hardware": metrics.get("environment", {}).get("hardware_note", "CPU"),
        },
        "dataset": {
            "name": extraction.get("dataset_name", "FER-2013"),
            "source_url": extraction.get("source_url", "https://huggingface.co/datasets/AutumnQiu/fer2013"),
            "raw_total": extraction.get("raw_total"),
            "extracted_total": extraction.get("extracted_total"),
            "dropped_total": extraction.get("dropped_total"),
            "detection_rate_pct": round(100.0 * extraction.get("detection_rate", 0.0), 1)
            if extraction.get("detection_rate") is not None
            else None,
            "train_rows": metrics.get("train_rows"),
            "test_rows": metrics.get("test_rows"),
            "license_and_ethics": extraction.get(
                "license_and_ethics",
                "FER-2013 yalnızca ticari olmayan akademik araştırma amaçlıdır.",
            ),
        },
        "headline_metrics": {
            "exported_model": exported_name,
            "cv_f1_macro_mean": exported_cv.get("cv_f1_macro_mean"),
            "cv_f1_macro_std": exported_cv.get("cv_f1_macro_std"),
            "test_f1_macro": exported_test.get("f1_macro"),
            "test_accuracy": exported_test.get("accuracy"),
            "test_precision_macro": exported_test.get("precision_macro"),
            "test_recall_macro": exported_test.get("recall_macro"),
            "dummy_most_frequent_test_f1": dummy_mf_test.get("f1_macro"),
            "dummy_stratified_test_f1": dummy_st_test.get("f1_macro"),
            "macro_roc_auc": limitations.get("macro_roc_auc"),
            "macro_pr_ap": limitations.get("macro_pr_ap"),
        },
        "model_comparison": model_rows,
        "measured_limitations": limitations.get("measured_limitations", []),
        "domain_shift_risk": limitations.get("domain_shift_risk", ""),
        "prohibited_uses": limitations.get(
            "prohibited_uses",
            [
                "Tıbbi, psikiyatrik veya psikolojik tanı koyma",
                "İşe alım ve insan kaynakları değerlendirmesi",
                "Sınav gözetimi",
                "Kolluk kuvvetleri veya birey gözetimi",
            ],
        ),
        "top_features": limitations.get("top_10_permutation_features", [])[:5],
        "privacy_note": (
            "Gönderdiğiniz fotoğraflar yalnızca sunucu belleğinde (RAM) anlık olarak işlenir, "
            "diske kaydedilmez, veritabanında tutulmaz ve üçüncü taraflarla paylaşılmaz."
        ),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ONNX_PATH.exists():
        raise RuntimeError(f"ONNX model not found at {ONNX_PATH}. Run 03_train_evaluate.py first.")
    if not DEFAULT_MODEL_PATH.exists():
        raise RuntimeError(f"FaceLandmarker model not found at {DEFAULT_MODEL_PATH}.")

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    landmarker, mp_module = create_landmarker(DEFAULT_MODEL_PATH, min_confidence=0.25)

    _state["session"] = session
    _state["input_name"] = session.get_inputs()[0].name
    _state["landmarker"] = landmarker
    _state["mp"] = mp_module
    _state["model_card"] = _build_model_card()

    try:
        yield
    finally:
        lm = _state.get("landmarker")
        if lm is not None and hasattr(lm, "close"):
            lm.close()


app = FastAPI(
    title="Duygu Tanıma ML API",
    description="MediaPipe FaceLandmarker + ONNX ile yüz ifadesinden 7 sınıflı duygu tahmini.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _state["session"] is not None,
        "landmarker_loaded": _state["landmarker"] is not None,
        "runtime": "onnxruntime",
    }


@app.get("/api/model-card")
async def get_model_card() -> JSONResponse:
    card = _state.get("model_card") or _build_model_card()
    return JSONResponse(content=card)


@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)) -> JSONResponse:
    if _state["session"] is None or _state["landmarker"] is None:
        raise HTTPException(status_code=503, detail="Model henüz hazır değil.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Boş dosya gönderildi.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Dosya boyutu çok büyük (maksimum 10 MB).",
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Geçersiz görsel dosyası. Lütfen JPG, PNG veya WEBP formatında bir fotoğraf seçin.",
        )

    t_total_start = time.perf_counter()

    # MediaPipe Tasks FaceLandmarker is not guaranteed thread-safe across concurrent calls.
    t_ext_start = time.perf_counter()
    with _state["lock"]:
        extracted = extract_features_from_rgb(_state["landmarker"], _state["mp"], rgb)
    extract_ms = (time.perf_counter() - t_ext_start) * 1000.0

    if extracted is None:
        return JSONResponse(
            content={
                "face_detected": False,
                "message": (
                    "Fotoğrafta yüz tespit edilemedi. Lütfen yüzünüzün net, düz ve "
                    "yeterli ışıkta göründüğü bir fotoğraf deneyin."
                ),
                "timing_ms": {
                    "extract_ms": round(extract_ms, 1),
                    "inference_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t_total_start) * 1000.0, 1),
                },
            }
        )

    x_in = np.asarray([extracted["features"]], dtype=np.float32)

    t_inf_start = time.perf_counter()
    outputs = _state["session"].run(None, {_state["input_name"]: x_in})
    inference_ms = (time.perf_counter() - t_inf_start) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    probs = np.asarray(outputs[1][0], dtype=np.float64)
    probs = np.clip(probs, 0.0, 1.0)
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    best_idx = int(np.argmax(probs))
    best_emotion = EMOTION_LABELS[best_idx]
    confidence = float(probs[best_idx])
    low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD

    prob_items = [
        {
            "label": emo,
            "label_tr": EMOTION_TR[emo],
            "emoji": EMOTION_EMOJI[emo],
            "probability": round(float(probs[i]), 4),
            "percent": round(float(probs[i]) * 100.0, 1),
        }
        for i, emo in enumerate(EMOTION_LABELS)
    ]
    prob_items.sort(key=lambda item: item["probability"], reverse=True)

    return JSONResponse(
        content={
            "face_detected": True,
            "emotion": best_emotion,
            "emotion_tr": EMOTION_TR[best_emotion],
            "emoji": EMOTION_EMOJI[best_emotion],
            "confidence": round(confidence, 4),
            "confidence_percent": round(confidence * 100.0, 1),
            "low_confidence": low_confidence,
            "warning": (
                "Sonuç belirsiz, daha net ve aydınlık bir yüz fotoğrafı deneyin."
                if low_confidence
                else None
            ),
            "probabilities": prob_items,
            "timing_ms": {
                "extract_ms": round(extract_ms, 1),
                "inference_ms": round(inference_ms, 2),
                "total_ms": round(total_ms, 1),
            },
        }
    )
