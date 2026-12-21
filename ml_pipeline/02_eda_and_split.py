"""Stratified 80/20 split and strictly train-only EDA visualizations (Soru 1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.feature_extractor import EMOTION_LABELS, EMOTION_TR, FEATURE_NAMES  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "ml_pipeline" / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    features_path = PROCESSED_DIR / "features.csv"
    if not features_path.exists():
        raise FileNotFoundError(f"Missing {features_path}. Run 01_extract_features.py first.")

    df = pd.read_csv(features_path)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(df[FEATURE_NAMES], df["label"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    # IMPORTANT: From this point forward, ONLY train_df is used for EDA (no test leakage).
    del df, test_df

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df["label"]

    missing_counts = {col: int(X_train[col].isna().sum()) for col in FEATURE_NAMES}
    total_missing = sum(missing_counts.values())

    # IQR outlier counts on training set
    outlier_counts = {}
    for col in FEATURE_NAMES:
        s = X_train[col].dropna()
        q1, q3 = np.percentile(s, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[col] = int(((s < lower) | (s > upper)).sum())

    top_outliers = sorted(outlier_counts.items(), key=lambda x: x[1], reverse=True)[:10]

    # Class distribution on training set
    class_counts = {}
    for idx, emo in enumerate(EMOTION_LABELS):
        n = int((y_train == idx).sum())
        class_counts[emo] = {
            "count": n,
            "pct": round(100.0 * n / len(train_df), 2),
        }
    counts_only = [v["count"] for v in class_counts.values()]
    imbalance_ratio = round(max(counts_only) / max(1, min(counts_only)), 2)

    # Correlation matrix on training set only
    corr = X_train.corr()
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if np.isfinite(val):
                pairs.append((cols[i], cols[j], round(val, 4)))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    top_corr_pairs = [
        {"feature_a": a, "feature_b": b, "corr": c} for a, b, c in pairs[:12]
    ]

    # Figure 1: Training Class Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    labels_tr = [f"{EMOTION_TR[e]}\n({e})" for e in EMOTION_LABELS]
    colors = sns.color_palette("viridis", len(EMOTION_LABELS))
    bars = ax.bar(labels_tr, counts_only, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_title("Eğitim Kümesi Sınıf Dağılımı (FER-2013, Sadece Train - %80)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Duygu Sınıfı")
    ax.set_ylabel("Örnek Sayısı")
    for bar, emo in zip(bars, EMOTION_LABELS):
        h = bar.get_height()
        pct = class_counts[emo]["pct"]
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(counts_only) * 0.015, f"{int(h)}\n(%{pct})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(counts_only) * 1.18)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # Figure 2: Training Feature Correlation Matrix
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.2,
        cbar_kws={"shrink": 0.75, "label": "Pearson Korelasyonu"},
        xticklabels=True,
        yticklabels=True,
        ax=ax,
    )
    ax.set_title("Öznitelik Korelasyon Matrisi (Yalnızca Eğitim Kümesi, 37 Özellik)", fontsize=14, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_matrix.png", dpi=150)
    plt.close(fig)

    # Figure 3: Key Feature Distributions / Boxplots (Outliers & Class Separation)
    key_features = [
        ("mouth_aspect_ratio", "Ağız En-Boy Oranı"),
        ("lip_corner_pull_left", "Sol Dudak Köşesi Eğimi"),
        ("left_brow_height", "Sol Kaş Yüksekliği"),
        ("bs_mouthSmileLeft", "Gülümseme Skoru (Sol)"),
        ("bs_jawOpen", "Çene Açıklığı Skoru"),
        ("bs_browDownLeft", "Kaş Çatma Skoru (Sol)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    order = EMOTION_LABELS
    for ax, (feat, title_tr) in zip(axes.flat, key_features):
        sns.boxplot(
            data=train_df,
            x="emotion",
            y=feat,
            order=order,
            hue="emotion",
            palette="Set2",
            legend=False,
            fliersize=1.5,
            linewidth=0.8,
            ax=ax,
        )
        ax.set_title(f"{title_tr}\n({feat})", fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Değer")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle("Seçilmiş 6 Yüz Özniteliğinin Duygulara Göre Dağılımı ve Aykırı Değerleri (Yalnızca Train)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "eda_feature_distributions.png", dpi=150)
    plt.close(fig)

    eda_summary = {
        "split_strategy": "StratifiedShuffleSplit (80% train / 20% test, random_state=42)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_idx)),
        "num_features": len(FEATURE_NAMES),
        "train_class_distribution": class_counts,
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "total_missing_values_train": int(total_missing),
        "missing_counts_train": missing_counts,
        "top_outlier_features_iqr": [
            {"feature": k, "outlier_count": v, "outlier_pct": round(100.0 * v / len(train_df), 2)}
            for k, v in top_outliers
        ],
        "top_correlated_pairs": top_corr_pairs,
        "leakage_note": "All EDA plots, statistics, missing counts, IQR outliers, and correlations were computed exclusively on train.csv.",
    }
    summary_path = ARTIFACTS_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== SPLIT & TRAIN-ONLY EDA SUMMARY ===")
    print(f"Train: {len(train_df)} rows | Test (untouched): {len(test_idx)} rows")
    print(f"Imbalance ratio (max/min): {imbalance_ratio}x | Missing values in train: {total_missing}")
    print(f"Saved EDA summary: {summary_path}")
    print(f"Saved figures in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
