"""Download FER-2013 Parquet splits and extract MediaPipe FaceLandmarker features."""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.feature_extractor import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    EMOTION_LABELS,
    FEATURE_NAMES,
    create_landmarker,
    ensure_landmarker_model,
    extract_features_from_rgb,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PARQUET_URLS = {
    "train": "https://huggingface.co/api/datasets/AutumnQiu/fer2013/parquet/default/train/0.parquet",
    "valid": "https://huggingface.co/api/datasets/AutumnQiu/fer2013/parquet/default/valid/0.parquet",
    "test": "https://huggingface.co/api/datasets/AutumnQiu/fer2013/parquet/default/test/0.parquet",
}

_WORKER_LANDMARKER = None
_WORKER_MP = None


def _init_worker(model_path_str: str) -> None:
    os.environ["GLOG_minloglevel"] = "2"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    global _WORKER_LANDMARKER, _WORKER_MP
    _WORKER_LANDMARKER, _WORKER_MP = create_landmarker(Path(model_path_str), min_confidence=0.25)


def _process_chunk(records: list[tuple[int, int, bytes]]) -> dict:
    rows = []
    raw_counts: Counter[int] = Counter()
    extracted_counts: Counter[int] = Counter()
    corrupted = 0
    no_face = 0

    for sample_id, label, img_bytes in records:
        raw_counts[label] += 1
        try:
            with Image.open(io.BytesIO(img_bytes)) as img:
                rgb = np.array(img.convert("RGB"), dtype=np.uint8)
        except Exception:
            corrupted += 1
            continue

        extracted = extract_features_from_rgb(_WORKER_LANDMARKER, _WORKER_MP, rgb)
        if extracted is None:
            no_face += 1
            continue

        extracted_counts[label] += 1
        row = [
            sample_id,
            label,
            EMOTION_LABELS[label],
            round(extracted["mean_brightness"], 4),
            round(extracted["head_yaw_proxy"], 6),
        ] + extracted["features"]
        rows.append(row)

    return {
        "rows": rows,
        "raw_counts": dict(raw_counts),
        "extracted_counts": dict(extracted_counts),
        "corrupted": corrupted,
        "no_face": no_face,
    }


def download_parquet_splits() -> dict[str, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split_name, url in PARQUET_URLS.items():
        out_path = RAW_DIR / f"fer2013_{split_name}.parquet"
        if out_path.exists() and out_path.stat().st_size > 1_000_000:
            print(f"[cache] {split_name}: {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"[download] {split_name} <- {url}")
            with requests.get(url, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with out_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            print(f"[saved] {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")
        paths[split_name] = out_path
    return paths


def main() -> None:
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    model_path = ensure_landmarker_model(DEFAULT_MODEL_PATH)
    print(f"[model] FaceLandmarker: {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")

    parquet_paths = download_parquet_splits()

    all_records: list[tuple[int, int, bytes]] = []
    sample_id = 0
    for split_name in ("train", "valid", "test"):
        df = pd.read_parquet(parquet_paths[split_name])
        print(f"[load] {split_name}: {len(df)} rows, cols={list(df.columns)}")
        for img_obj, label in zip(df["image"].tolist(), df["label"].tolist()):
            img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            all_records.append((sample_id, int(label), img_bytes))
            sample_id += 1

    total_raw = len(all_records)
    num_workers = min(8, os.cpu_count() or 4)
    chunk_size = 500
    chunks = [all_records[i : i + chunk_size] for i in range(0, total_raw, chunk_size)]
    print(f"[extract] Processing {total_raw} images across {num_workers} workers ({len(chunks)} chunks)...")

    all_rows: list[list] = []
    raw_counts: Counter[int] = Counter()
    extracted_counts: Counter[int] = Counter()
    corrupted_total = 0
    no_face_total = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(str(model_path),),
    ) as executor:
        for idx, res in enumerate(executor.map(_process_chunk, chunks), start=1):
            all_rows.extend(res["rows"])
            for k, v in res["raw_counts"].items():
                raw_counts[k] += v
            for k, v in res["extracted_counts"].items():
                extracted_counts[k] += v
            corrupted_total += res["corrupted"]
            no_face_total += res["no_face"]
            if idx % 10 == 0 or idx == len(chunks):
                done = min(idx * chunk_size, total_raw)
                pct = 100.0 * len(all_rows) / max(1, done)
                print(
                    f"  [{idx:>2}/{len(chunks)}] processed={done:>5}/{total_raw} "
                    f"detected={len(all_rows):>5} ({pct:.1f}%) no_face={no_face_total} corrupt={corrupted_total}"
                )

    columns = ["sample_id", "label", "emotion", "mean_brightness", "head_yaw_proxy"] + FEATURE_NAMES
    features_df = pd.DataFrame(all_rows, columns=columns)
    features_path = PROCESSED_DIR / "features.csv"
    features_df.to_csv(features_path, index=False)

    duration_sec = round(time.perf_counter() - t0, 2)
    per_class = {}
    for idx, emo in enumerate(EMOTION_LABELS):
        raw_n = int(raw_counts.get(idx, 0))
        ext_n = int(extracted_counts.get(idx, 0))
        drop_n = raw_n - ext_n
        per_class[emo] = {
            "raw": raw_n,
            "extracted": ext_n,
            "dropped": drop_n,
            "detection_rate": round(ext_n / raw_n, 4) if raw_n else 0.0,
        }

    summary = {
        "dataset_name": "FER-2013 (AutumnQiu/fer2013 Parquet mirror)",
        "source_url": "https://huggingface.co/datasets/AutumnQiu/fer2013",
        "license_and_ethics": (
            "FER-2013 is distributed for non-commercial academic research (Kaggle ICML 2013 challenge). "
            "Images were scraped from the web (48x48 grayscale), so noisy labels, demographic bias, "
            "and consent limitations apply. Do not use for medical diagnosis, hiring, or surveillance."
        ),
        "feature_extractor": "MediaPipe FaceLandmarker (float16, 478 landmarks + ARKit blendshapes)",
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "raw_total": total_raw,
        "extracted_total": len(features_df),
        "corrupted_count": corrupted_total,
        "no_face_detected_count": no_face_total,
        "dropped_total": corrupted_total + no_face_total,
        "detection_rate": round(len(features_df) / max(1, total_raw), 4),
        "dropped_rate": round((corrupted_total + no_face_total) / max(1, total_raw), 4),
        "per_class": per_class,
        "extraction_duration_sec": duration_sec,
        "workers_used": num_workers,
    }

    summary_path = PROCESSED_DIR / "extraction_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== EXTRACTION SUMMARY ===")
    print(f"Total raw: {total_raw} | Extracted: {len(features_df)} ({summary['detection_rate']*100:.1f}%)")
    print(f"Dropped: {summary['dropped_total']} (no_face={no_face_total}, corrupt={corrupted_total})")
    print(f"Features CSV: {features_path}")
    print(f"Summary JSON: {summary_path}")
    print(f"Elapsed: {duration_sec:.1f}s")


if __name__ == "__main__":
    main()
