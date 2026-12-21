"""Evaluation figures, subgroup error analysis, permutation importance, PDP/ICE, and limitations (Soru 3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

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
    pipe = joblib.load(ARTIFACTS_DIR / "emotion_pipeline.joblib")
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    extraction_summary_path = PROCESSED_DIR / "extraction_summary.json"
    extraction_summary = (
        json.loads(extraction_summary_path.read_text(encoding="utf-8"))
        if extraction_summary_path.exists()
        else {}
    )

    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    X_test = test_df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    exported_name = metrics["exported_model"]
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)
    n_classes = len(EMOTION_LABELS)
    labels_tr = [EMOTION_TR[e] for e in EMOTION_LABELS]

    # 1. CV mean ± std vs Test Macro F1 Comparison
    model_order = list(metrics["models"].keys())
    cv_means = [metrics["models"][m]["cv_f1_macro_mean"] for m in model_order]
    cv_stds = [metrics["models"][m]["cv_f1_macro_std"] for m in model_order]
    acc_means = [metrics["models"][m]["cv_accuracy_mean"] for m in model_order]
    acc_stds = [metrics["models"][m]["cv_accuracy_std"] for m in model_order]

    x = np.arange(len(model_order))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width / 2, cv_means, width, yerr=cv_stds, capsize=4, label="CV Macro F1 (ort ± ss)", color="#2b6cb0")
    ax.bar(x + width / 2, acc_means, width, yerr=acc_stds, capsize=4, label="CV Accuracy (ort ± ss)", color="#68d391")

    for i, m in enumerate(model_order):
        if m in metrics["test_evaluations"]:
            tf1 = metrics["test_evaluations"][m]["f1_macro"]
            ax.scatter([i - width / 2], [tf1], color="#e53e3e", s=85, zorder=5, marker="D", label="Test Macro F1 (tek ölçüm)" if i == 0 else None)
            ax.text(i - width / 2, tf1 + 0.025, f"T:{tf1:.3f}", ha="center", fontsize=8, color="#c53030", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(model_order, rotation=18, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Skor")
    ax.set_title("Model Karşılaştırması: 5-Katlı CV (Ort ± SS) ve Tekil Test Skoru", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cv_vs_test_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix (Raw counts + Row-normalized percentages)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_tr, yticklabels=labels_tr, ax=axes[0], cbar=False)
    axes[0].set_title(f"Karışıklık Matrisi — Adet ({exported_name})", fontweight="bold")
    axes[0].set_xlabel("Tahmin Edilen Sınıf")
    axes[0].set_ylabel("Gerçek Sınıf")

    sns.heatmap(cm_norm * 100, annot=True, fmt=".1f", cmap="YlGnBu", xticklabels=labels_tr, yticklabels=labels_tr, ax=axes[1], cbar_kws={"label": "%"})
    axes[1].set_title(f"Karışıklık Matrisi — Satır Bazlı % ({exported_name})", fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen Sınıf")
    axes[1].set_ylabel("Gerçek Sınıf")

    fig.suptitle("Test Kümesi Karışıklık Matrisi", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Top off-diagonal confusion pairs
    confusion_pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append(
                    {
                        "true_emotion": EMOTION_LABELS[i],
                        "predicted_emotion": EMOTION_LABELS[j],
                        "count": int(cm[i, j]),
                        "rate_of_true_class_pct": round(100.0 * cm_norm[i, j], 2),
                    }
                )
    confusion_pairs.sort(key=lambda d: d["count"], reverse=True)

    # 3. Multi-class OvR ROC and Precision-Recall Curves
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    roc_aucs = {}
    pr_aps = {}
    palette = sns.color_palette("tab10", n_classes)

    for i, emo in enumerate(EMOTION_LABELS):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        roc_aucs[emo] = round(float(roc_auc), 4)
        axes[0].plot(fpr, tpr, color=palette[i], lw=1.8, label=f"{EMOTION_TR[emo]} (AUC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_bin[:, i], y_prob[:, i])
        pr_aps[emo] = round(float(ap), 4)
        axes[1].plot(rec, prec, color=palette[i], lw=1.8, label=f"{EMOTION_TR[emo]} (AP={ap:.3f})")

    macro_auc = float(np.mean(list(roc_aucs.values())))
    macro_ap = float(np.mean(list(pr_aps.values())))

    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[0].set_title(f"Çok Sınıflı ROC Eğrileri (Macro AUC={macro_auc:.3f})", fontweight="bold")
    axes[0].set_xlabel("Yanlış Pozitif Oranı (FPR)")
    axes[0].set_ylabel("Doğru Pozitif Oranı (TPR)")
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_title(f"Precision-Recall Eğrileri (Macro AP={macro_ap:.3f})", fontweight="bold")
    axes[1].set_xlabel("Recall (Duyarlılık)")
    axes[1].set_ylabel("Precision (Kesinlik)")
    axes[1].legend(fontsize=8, loc="upper right")

    fig.suptitle(f"Test Kümesi ROC ve PR Eğrileri ({exported_name})", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 4. Subgroup Error Analysis (Per-class F1, Brightness Tertiles, Head Angle)
    per_class_f1 = {}
    for i, emo in enumerate(EMOTION_LABELS):
        per_class_f1[emo] = round(float(f1_score(y_test == i, y_pred == i, zero_division=0)), 4)

    brightness = test_df["mean_brightness"].to_numpy()
    b_q1, b_q2 = np.percentile(brightness, [33.3, 66.7])
    b_groups = {
        f"Düşük (<{b_q1:.0f})": brightness < b_q1,
        f"Orta ({b_q1:.0f}–{b_q2:.0f})": (brightness >= b_q1) & (brightness <= b_q2),
        f"Yüksek (>{b_q2:.0f})": brightness > b_q2,
    }
    brightness_stats = {}
    for gname, mask in b_groups.items():
        brightness_stats[gname] = {
            "count": int(mask.sum()),
            "f1_macro": round(float(f1_score(y_test[mask], y_pred[mask], average="macro", zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_test[mask], y_pred[mask])), 4),
        }

    yaw = test_df["head_yaw_proxy"].to_numpy()
    yaw_thr = float(np.percentile(yaw, 75))
    angle_groups = {
        f"Ön Cephe (≤{yaw_thr:.3f})": yaw <= yaw_thr,
        f"Açılı/Yan (>{yaw_thr:.3f})": yaw > yaw_thr,
    }
    angle_stats = {}
    for gname, mask in angle_groups.items():
        angle_stats[gname] = {
            "count": int(mask.sum()),
            "f1_macro": round(float(f1_score(y_test[mask], y_pred[mask], average="macro", zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_test[mask], y_pred[mask])), 4),
        }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    # Panel A: Per-class F1
    f1_vals = [per_class_f1[e] for e in EMOTION_LABELS]
    axes[0].bar(labels_tr, f1_vals, color=sns.color_palette("mako", n_classes))
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Sınıf Bazlı Test F1 Skoru", fontweight="bold")
    axes[0].set_ylabel("F1 Skoru")
    axes[0].tick_params(axis="x", rotation=25)
    for i, v in enumerate(f1_vals):
        axes[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    # Panel B: Brightness subgroups
    b_names = list(brightness_stats.keys())
    b_f1 = [brightness_stats[k]["f1_macro"] for k in b_names]
    b_acc = [brightness_stats[k]["accuracy"] for k in b_names]
    xb = np.arange(len(b_names))
    axes[1].bar(xb - 0.18, b_f1, 0.35, label="Macro F1", color="#dd6b20")
    axes[1].bar(xb + 0.18, b_acc, 0.35, label="Accuracy", color="#3182ce")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(b_names, rotation=15)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Parlaklık Alt Gruplarına Göre Başarım", fontweight="bold")
    axes[1].legend(fontsize=8)
    for i, (f1v, accv) in enumerate(zip(b_f1, b_acc)):
        axes[1].text(i - 0.18, f1v + 0.02, f"{f1v:.2f}", ha="center", fontsize=8)
        axes[1].text(i + 0.18, accv + 0.02, f"{accv:.2f}", ha="center", fontsize=8)

    # Panel C: Head angle subgroups
    a_names = list(angle_stats.keys())
    a_f1 = [angle_stats[k]["f1_macro"] for k in a_names]
    a_acc = [angle_stats[k]["accuracy"] for k in a_names]
    xa = np.arange(len(a_names))
    axes[2].bar(xa - 0.18, a_f1, 0.35, label="Macro F1", color="#805ad5")
    axes[2].bar(xa + 0.18, a_acc, 0.35, label="Accuracy", color="#38a169")
    axes[2].set_xticks(xa)
    axes[2].set_xticklabels(a_names, rotation=15)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_title("Baş Açısı Alt Gruplarına Göre Başarım", fontweight="bold")
    axes[2].legend(fontsize=8)
    for i, (f1v, accv) in enumerate(zip(a_f1, a_acc)):
        axes[2].text(i - 0.18, f1v + 0.02, f"{f1v:.2f}", ha="center", fontsize=8)
        axes[2].text(i + 0.18, accv + 0.02, f"{accv:.2f}", ha="center", fontsize=8)

    fig.suptitle(f"Alt Grup ve Sınıf Bazlı Hata Analizi ({exported_name})", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES_DIR / "error_analysis_subgroups.png", dpi=150)
    plt.close(fig)

    # 5. Permutation Importance on test set
    print("[xai] Computing permutation importance (n_repeats=10)...")
    perm = permutation_importance(
        pipe,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    order_idx = np.argsort(perm.importances_mean)[::-1]
    top_n = 15
    top_idx = order_idx[:top_n][::-1]
    top_names = [FEATURE_NAMES[i] for i in top_idx]
    top_means = perm.importances_mean[top_idx]
    top_stds = perm.importances_std[top_idx]

    fig, ax = plt.subplots(figsize=(10, 6.8))
    ax.barh(top_names, top_means, xerr=top_stds, color="#319795", edgecolor="black", linewidth=0.5, capsize=3)
    ax.set_title(f"Permütasyon Önemi — En Önemli 15 Özellik ({exported_name})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Macro F1 Düşüşü (ortalama ± ss)")
    ax.set_ylabel("Öznitelik")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)

    top_10_features = [
        {
            "feature": FEATURE_NAMES[int(i)],
            "importance_mean": round(float(perm.importances_mean[i]), 5),
            "importance_std": round(float(perm.importances_std[i]), 5),
        }
        for i in order_idx[:10]
    ]

    # 6. PDP / ICE plots for Top 2 features
    top_2_indices = [int(order_idx[0]), int(order_idx[1])]
    top_2_names = [FEATURE_NAMES[i] for i in top_2_indices]
    # Pick target class with highest mean predicted probability sensitivity to top feature (default happy=3 if clear)
    # Cast to float64 so pandas 3.x allows sklearn PDP grid assignment without LossySetitemError.
    X_test_df = pd.DataFrame(X_test.astype(np.float64), columns=FEATURE_NAMES)
    corr_probs = [
        abs(float(np.corrcoef(X_test[:, top_2_indices[0]], y_prob[:, c])[0, 1]))
        for c in range(n_classes)
    ]
    target_class_idx = int(np.argmax(corr_probs))
    target_class_name = EMOTION_LABELS[target_class_idx]
    target_class_tr = EMOTION_TR[target_class_name]

    print(f"[xai] Plotting PDP/ICE for {top_2_names} targeting class '{target_class_name}'...")
    fig, ax = plt.subplots(figsize=(13, 5.4))
    PartialDependenceDisplay.from_estimator(
        pipe,
        X_test_df,
        features=top_2_names,
        target=target_class_idx,
        kind="both",
        subsample=150,
        random_state=42,
        ice_lines_kw={"color": "#4299e1", "alpha": 0.18, "linewidth": 0.7},
        pd_line_kw={"color": "#c53030", "linewidth": 2.4},
        ax=ax,
    )
    fig.suptitle(
        f"PDP ve ICE Grafikleri — Hedef Sınıf: {target_class_tr} ({target_class_name}) | {exported_name}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES_DIR / "pdp_ice_top_features.png", dpi=150)
    plt.close(fig)

    # Dynamic measured limitations report
    worst_emo = min(per_class_f1, key=per_class_f1.get)
    best_emo = max(per_class_f1, key=per_class_f1.get)
    b_keys = list(brightness_stats.keys())
    low_light_f1 = brightness_stats[b_keys[0]]["f1_macro"]
    high_light_f1 = brightness_stats[b_keys[-1]]["f1_macro"]
    mid_light_f1 = brightness_stats[b_keys[1]]["f1_macro"]
    a_keys = list(angle_stats.keys())
    frontal_f1 = angle_stats[a_keys[0]]["f1_macro"]
    angled_f1 = angle_stats[a_keys[1]]["f1_macro"]

    det_rate_pct = round(100.0 * extraction_summary.get("detection_rate", 0.0), 2)
    drop_rate_pct = round(100.0 * extraction_summary.get("dropped_rate", 0.0), 2)
    dropped_total = extraction_summary.get("dropped_total", 0)

    limitations = {
        "model_evaluated": exported_name,
        "macro_roc_auc": round(macro_auc, 4),
        "macro_pr_ap": round(macro_ap, 4),
        "per_class_roc_auc": roc_aucs,
        "per_class_pr_ap": pr_aps,
        "per_class_test_f1": per_class_f1,
        "brightness_subgroups": brightness_stats,
        "head_angle_subgroups": angle_stats,
        "top_confusion_pairs": confusion_pairs[:8],
        "top_10_permutation_features": top_10_features,
        "pdp_target_class": target_class_name,
        "measured_limitations": [
            (
                f"En düşük sınıf başarımı: '{EMOTION_TR[worst_emo]}' ({worst_emo}) sınıfında F1={per_class_f1[worst_emo]:.4f} "
                f"(en yüksek '{EMOTION_TR[best_emo]}': F1={per_class_f1[best_emo]:.4f}). "
                "Sınıf dengesizliği ve ince yüz kası farkları belirleyicidir."
            ),
            (
                f"Işık hassasiyeti: Düşük parlaklık grubunda Macro F1={low_light_f1:.4f}, "
                f"orta parlaklıkta {mid_light_f1:.4f}, yüksek parlaklıkta {high_light_f1:.4f} ölçülmüştür "
                f"(düşük vs yüksek farkı: {low_light_f1 - high_light_f1:+.4f})."
            ),
            (
                f"Baş açısı etkisi: Ön cephe karelerinde Macro F1={frontal_f1:.4f}, "
                f"açılı/yan yüzlerde {angled_f1:.4f} ölçülmüştür (fark: {angled_f1 - frontal_f1:+.4f})."
            ),
            (
                f"Yüz tespiti kaybı: FER-2013 ham karelerinin %{drop_rate_pct} kadarı ({dropped_total} görsel) "
                f"MediaPipe FaceLandmarker tarafından tespit edilememiş veya bozuk olduğu için elenmiştir "
                f"(tespit oranı: %{det_rate_pct})."
            ),
        ],
        "domain_shift_risk": (
            "Model 48x48 piksel boyutunda, gri tonlamalı ve web'den toplanmış eski FER-2013 görselleriyle eğitilmiştir. "
            "Modern telefon kameralarındaki yüksek çözünürlüklü, renkli, farklı açı/makyaj/gözlük/kısmi kapanma içeren "
            "selfie'lerde veri kayması (domain shift) nedeniyle performans farklılıkları görülebilir."
        ),
        "prohibited_uses": [
            "Tıbbi, psikiyatrik veya psikolojik tanı koyma",
            "İşe alım, mülakat ve insan kaynakları değerlendirme süreçleri",
            "Sınav gözetimi, öğrenci dikkat/duygu puanlaması",
            "Kolluk kuvvetleri, güvenlik veya birey gözetimi",
        ],
    }

    lim_path = ARTIFACTS_DIR / "limitations.json"
    lim_path.write_text(json.dumps(limitations, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== EXPLAINABILITY & ERROR ANALYSIS DONE ===")
    print(f"Macro ROC AUC: {macro_auc:.4f} | Macro PR AP: {macro_ap:.4f}")
    print(f"Worst class: {worst_emo} (F1={per_class_f1[worst_emo]:.4f}) | Best: {best_emo} (F1={per_class_f1[best_emo]:.4f})")
    print(f"Brightness Macro F1: { {k: v['f1_macro'] for k, v in brightness_stats.items()} }")
    print(f"Head angle Macro F1: { {k: v['f1_macro'] for k, v in angle_stats.items()} }")
    print(f"Top 5 permutation features: {[f['feature'] for f in top_10_features[:5]]}")
    print(f"Saved limitations: {lim_path}")


if __name__ == "__main__":
    main()
