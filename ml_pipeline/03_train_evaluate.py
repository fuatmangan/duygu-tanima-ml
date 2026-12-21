"""Train Dummy + ML pipelines with StratifiedKFold CV, tuning, overfitting check, and ONNX export (Soru 2)."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*")

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import sklearn
import xgboost as xgb
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.feature_extractor import EMOTION_LABELS, FEATURE_NAMES  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "ml_pipeline" / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

SCORING = {
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
}


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def summarize_cv_dict(cv_out: dict) -> dict:
    return {
        "cv_f1_macro_mean": round(float(np.mean(cv_out["test_f1_macro"])), 4),
        "cv_f1_macro_std": round(float(np.std(cv_out["test_f1_macro"])), 4),
        "train_f1_macro_mean": round(float(np.mean(cv_out["train_f1_macro"])), 4),
        "train_f1_macro_std": round(float(np.std(cv_out["train_f1_macro"])), 4),
        "cv_accuracy_mean": round(float(np.mean(cv_out["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(cv_out["test_accuracy"])), 4),
        "cv_precision_macro_mean": round(float(np.mean(cv_out["test_precision_macro"])), 4),
        "cv_recall_macro_mean": round(float(np.mean(cv_out["test_recall_macro"])), 4),
        "overfit_gap_f1": round(
            float(np.mean(cv_out["train_f1_macro"]) - np.mean(cv_out["test_f1_macro"])),
            4,
        ),
    }


def summarize_best_search(search) -> dict:
    idx = search.best_index_
    cv_res = search.cv_results_
    return {
        "cv_f1_macro_mean": round(float(cv_res["mean_test_f1_macro"][idx]), 4),
        "cv_f1_macro_std": round(float(cv_res["std_test_f1_macro"][idx]), 4),
        "train_f1_macro_mean": round(float(cv_res["mean_train_f1_macro"][idx]), 4),
        "train_f1_macro_std": round(float(cv_res["std_train_f1_macro"][idx]), 4),
        "cv_accuracy_mean": round(float(cv_res["mean_test_accuracy"][idx]), 4),
        "cv_accuracy_std": round(float(cv_res["std_test_accuracy"][idx]), 4),
        "cv_precision_macro_mean": round(float(cv_res["mean_test_precision_macro"][idx]), 4),
        "cv_recall_macro_mean": round(float(cv_res["mean_test_recall_macro"][idx]), 4),
        "overfit_gap_f1": round(
            float(cv_res["mean_train_f1_macro"][idx] - cv_res["mean_test_f1_macro"][idx]),
            4,
        ),
    }


def eval_test_once(pipe: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    preds = pipe.predict(X_test)
    report = classification_report(
        y_test,
        preds,
        target_names=EMOTION_LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "f1_macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision_macro": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
        "per_class": {
            emo: {
                "precision": round(float(report[emo]["precision"]), 4),
                "recall": round(float(report[emo]["recall"]), 4),
                "f1": round(float(report[emo]["f1-score"]), 4),
                "support": int(report[emo]["support"]),
            }
            for emo in EMOTION_LABELS
        },
    }


def export_pipeline_to_onnx(pipe: Pipeline, model_name: str, onnx_path: Path, X_sample: np.ndarray) -> dict:
    """Convert fitted Pipeline to ONNX and verify numeric parity against sklearn."""
    initial_types = [("float_input", FloatTensorType([None, X_sample.shape[1]]))]
    clf = pipe.named_steps["clf"]

    if isinstance(clf, xgb.XGBClassifier):
        from onnxmltools.convert.xgboost.operator_converters.XGBoost import (
            convert_xgboost,
        )

        update_registered_converter(
            xgb.XGBClassifier,
            "XGBoostXGBClassifier",
            calculate_linear_classifier_output_shapes,
            convert_xgboost,
            options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
        )

    onx = convert_sklearn(
        pipe,
        initial_types=initial_types,
        options={id(clf): {"zipmap": False}},
        target_opset={"": 15, "ai.onnx.ml": 3},
    )
    raw_bytes = onx.SerializeToString()
    max_budget_bytes = 25 * 1024 * 1024
    if len(raw_bytes) > max_budget_bytes:
        raise ValueError(
            f"ONNX model size ({len(raw_bytes) / (1024 * 1024):.1f} MB) exceeds 25 MB mobile/Render budget."
        )
    onnx_path.write_bytes(raw_bytes)

    # Verify parity with onnxruntime
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    X_f32 = np.asarray(X_sample, dtype=np.float32)
    ort_out = sess.run(None, {in_name: X_f32})
    ort_labels = np.asarray(ort_out[0]).ravel()
    ort_probs = np.asarray(ort_out[1], dtype=np.float64)

    sk_labels = np.asarray(pipe.predict(X_f32)).ravel()
    sk_probs = np.asarray(pipe.predict_proba(X_f32), dtype=np.float64)

    max_prob_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    label_match_rate = float(np.mean(sk_labels == ort_labels))
    assert label_match_rate >= 0.98, f"ONNX label mismatch: {label_match_rate}"
    assert max_prob_diff < 0.015, f"ONNX prob diff too large: {max_prob_diff}"

    return {
        "model_name": model_name,
        "onnx_path": str(onnx_path),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "parity_samples": int(len(X_f32)),
        "label_match_rate": label_match_rate,
        "max_prob_diff": round(max_prob_diff, 8),
        "status": "verified",
    }


def plot_regularization_sweep(X_train: np.ndarray, y_train: np.ndarray, cv: StratifiedKFold) -> dict:
    """Visualize train vs validation Macro F1 across regularization knobs."""
    c_values = [0.001, 0.01, 0.1, 1.0, 10.0, 50.0]
    lr_train, lr_val = [], []
    for c in c_values:
        res = cross_validate(
            make_pipeline(LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=42)),
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            return_train_score=True,
            n_jobs=-1,
        )
        lr_train.append(float(np.mean(res["train_score"])))
        lr_val.append(float(np.mean(res["test_score"])))

    depths = [4, 8, 12, 16, 22, None]
    depth_labels = [str(d) if d is not None else "Sınırsız" for d in depths]
    rf_train, rf_val = [], []
    for d in depths:
        res = cross_validate(
            make_pipeline(
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=d,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                )
            ),
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            return_train_score=True,
            n_jobs=-1,
        )
        rf_train.append(float(np.mean(res["train_score"])))
        rf_val.append(float(np.mean(res["test_score"])))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(c_values, lr_train, marker="o", label="Eğitim (Train) Macro F1")
    axes[0].plot(c_values, lr_val, marker="s", label="Doğrulama (CV) Macro F1")
    axes[0].set_xscale("log")
    axes[0].set_title("LogisticRegression: Düzenlileştirme (C) Etkisi", fontweight="bold")
    axes[0].set_xlabel("C (ters düzenlileştirme gücü, log ölçek)")
    axes[0].set_ylabel("Macro F1")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    x_idx = np.arange(len(depths))
    axes[1].plot(x_idx, rf_train, marker="o", label="Eğitim (Train) Macro F1")
    axes[1].plot(x_idx, rf_val, marker="s", label="Doğrulama (CV) Macro F1")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(depth_labels)
    axes[1].set_title("RandomForest: Ağaç Derinliği (max_depth) Etkisi", fontweight="bold")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Aşırı Öğrenme (Overfitting) ve Düzenlileştirme Analizi (5-Fold CV)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "regularization_overfitting.png", dpi=150)
    plt.close(fig)

    return {
        "logistic_regression_C": {
            "C_values": c_values,
            "train_f1_macro": [round(v, 4) for v in lr_train],
            "cv_f1_macro": [round(v, 4) for v in lr_val],
        },
        "random_forest_max_depth": {
            "max_depth_values": depth_labels,
            "train_f1_macro": [round(v, 4) for v in rf_train],
            "cv_f1_macro": [round(v, 4) for v in rf_val],
        },
    }


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train = train_df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_test = test_df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Record environment & hardware metadata
    import mediapipe as mp

    env_info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "gpu_used": False,
        "hardware_note": "CPU only",
        "libraries": {
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "mediapipe": mp.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }

    results: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}

    # 1. Dummy Baselines
    for dummy_name, strat in [
        ("Dummy (most_frequent)", "most_frequent"),
        ("Dummy (stratified)", "stratified"),
    ]:
        t0 = time.perf_counter()
        pipe = make_pipeline(DummyClassifier(strategy=strat, random_state=42))
        cv_out = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - t0, 2)
        results[dummy_name] = {
            **summarize_cv_dict(cv_out),
            "train_time_sec": elapsed,
            "best_params": {"strategy": strat},
            "search_space": "baseline (no tuning)",
        }
        fitted_models[dummy_name] = pipe
        print(
            f"[{dummy_name}] CV F1={results[dummy_name]['cv_f1_macro_mean']:.4f} "
            f"± {results[dummy_name]['cv_f1_macro_std']:.4f} | time={elapsed}s"
        )

    # 2. Tuned Models
    searches = [
        (
            "LogisticRegression",
            GridSearchCV(
                estimator=make_pipeline(
                    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
                ),
                param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
                scoring=SCORING,
                refit="f1_macro",
                cv=cv,
                return_train_score=True,
                n_jobs=-1,
            ),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        (
            "RandomForest",
            RandomizedSearchCV(
                estimator=make_pipeline(
                    RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
                ),
                param_distributions={
                    "clf__n_estimators": [150, 200],
                    "clf__max_depth": [10, 14, 16],
                    "clf__min_samples_leaf": [2, 4, 6],
                    "clf__max_features": ["sqrt", "log2"],
                },
                n_iter=6,
                scoring=SCORING,
                refit="f1_macro",
                cv=cv,
                return_train_score=True,
                random_state=42,
                n_jobs=-1,
            ),
            {
                "clf__n_estimators": [150, 200],
                "clf__max_depth": [10, 14, 16],
                "clf__min_samples_leaf": [2, 4, 6],
                "clf__max_features": ["sqrt", "log2"],
            },
        ),
        (
            "MLP",
            GridSearchCV(
                estimator=make_pipeline(
                    MLPClassifier(early_stopping=True, max_iter=300, random_state=42)
                ),
                param_grid={
                    "clf__hidden_layer_sizes": [(128, 64), (256, 128)],
                    "clf__alpha": [1e-4, 1e-2, 1e-1],
                },
                scoring=SCORING,
                refit="f1_macro",
                cv=cv,
                return_train_score=True,
                n_jobs=-1,
            ),
            {
                "clf__hidden_layer_sizes": ["(128, 64)", "(256, 128)"],
                "clf__alpha": [1e-4, 1e-2, 1e-1],
            },
        ),
        (
            "HistGradientBoosting",
            RandomizedSearchCV(
                estimator=make_pipeline(
                    HistGradientBoostingClassifier(class_weight="balanced", random_state=42)
                ),
                param_distributions={
                    "clf__max_iter": [150, 250],
                    "clf__max_depth": [6, 10],
                    "clf__learning_rate": [0.05, 0.1],
                    "clf__l2_regularization": [0.0, 0.1, 1.0],
                },
                n_iter=6,
                scoring=SCORING,
                refit="f1_macro",
                cv=cv,
                return_train_score=True,
                random_state=42,
                n_jobs=-1,
            ),
            {
                "clf__max_iter": [150, 250],
                "clf__max_depth": [6, 10],
                "clf__learning_rate": [0.05, 0.1],
                "clf__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
        (
            "XGBoost",
            RandomizedSearchCV(
                estimator=make_pipeline(
                    xgb.XGBClassifier(
                        objective="multi:softprob",
                        num_class=len(EMOTION_LABELS),
                        base_score=0.5,
                        eval_metric="mlogloss",
                        tree_method="hist",
                        random_state=42,
                        n_jobs=-1,
                    )
                ),
                param_distributions={
                    "clf__n_estimators": [200, 300],
                    "clf__max_depth": [5, 7],
                    "clf__learning_rate": [0.05, 0.1],
                    "clf__subsample": [0.8, 1.0],
                    "clf__reg_alpha": [0.0, 0.5, 1.0],
                },
                n_iter=5,
                scoring=SCORING,
                refit="f1_macro",
                cv=cv,
                return_train_score=True,
                random_state=42,
                n_jobs=1,
            ),
            {
                "clf__n_estimators": [200, 300],
                "clf__max_depth": [5, 7],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
                "clf__reg_alpha": [0.0, 0.5, 1.0],
            },
        ),
    ]

    for name, search, space in searches:
        print(f"\n[search] Training & tuning {name} ...")
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - t0, 2)
        summary = summarize_best_search(search)
        best_params = {k: (str(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()}
        results[name] = {
            **summary,
            "train_time_sec": elapsed,
            "best_params": best_params,
            "search_space": space,
        }
        fitted_models[name] = search.best_estimator_
        print(
            f"[{name}] CV F1={summary['cv_f1_macro_mean']:.4f} ± {summary['cv_f1_macro_std']:.4f} "
            f"| Train F1={summary['train_f1_macro_mean']:.4f} | Gap={summary['overfit_gap_f1']:.4f} "
            f"| time={elapsed}s | params={best_params}"
        )

    # Regularization sensitivity plot
    print("\n[overfit] Running regularization sweep...")
    reg_sweep = plot_regularization_sweep(X_train, y_train, cv)

    # Select best model strictly by CV Macro F1
    real_models = [k for k in results if not k.startswith("Dummy")]
    ranked = sorted(real_models, key=lambda k: results[k]["cv_f1_macro_mean"], reverse=True)
    best_name = ranked[0]
    best_pipe = fitted_models[best_name]
    print(f"\n[select] Best model by CV Macro F1: {best_name} ({results[best_name]['cv_f1_macro_mean']:.4f})")

    # Try ONNX export on ranked models (prefer top CV model)
    onnx_path = ARTIFACTS_DIR / "model.onnx"
    joblib_path = ARTIFACTS_DIR / "emotion_pipeline.joblib"
    onnx_info = None
    exported_name = best_name
    exported_pipe = best_pipe

    for candidate in ranked:
        try:
            print(f"[onnx] Attempting export of {candidate} ...")
            onnx_info = export_pipeline_to_onnx(
                fitted_models[candidate], candidate, onnx_path, X_test[:50]
            )
            exported_name = candidate
            exported_pipe = fitted_models[candidate]
            print(
                f"[onnx] Verified {candidate}: size={onnx_info['onnx_size_kb']} KB, "
                f"max_prob_diff={onnx_info['max_prob_diff']}"
            )
            break
        except Exception as exc:
            print(f"[onnx] Failed for {candidate}: {exc}")

    if onnx_info is None:
        raise RuntimeError("ONNX export failed for all candidate models.")

    # Save exact same pipeline as joblib so Python/ONNX/explainer match 100%
    joblib.dump(exported_pipe, joblib_path)
    print(f"[save] joblib pipeline: {joblib_path} ({joblib_path.stat().st_size / 1024.0:.1f} KB)")

    # Single final test evaluation (Dummy baselines + best exported model; if different, also top CV model)
    print("\n[test] Evaluating once on held-out test set...")
    test_evaluations = {}
    for eval_name in ["Dummy (most_frequent)", "Dummy (stratified)", exported_name]:
        test_evaluations[eval_name] = eval_test_once(fitted_models[eval_name], X_test, y_test)
        te = test_evaluations[eval_name]
        print(
            f"  Test {eval_name}: Macro F1={te['f1_macro']:.4f} | "
            f"Acc={te['accuracy']:.4f} | Prec={te['precision_macro']:.4f} | Rec={te['recall_macro']:.4f}"
        )
    if best_name != exported_name:
        test_evaluations[best_name] = eval_test_once(best_pipe, X_test, y_test)

    metrics = {
        "environment": env_info,
        "cv_protocol": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "selection_metric": "f1_macro",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "emotion_labels": EMOTION_LABELS,
        "models": results,
        "ranked_models_by_cv_f1": ranked,
        "best_cv_model": best_name,
        "exported_model": exported_name,
        "test_evaluations": test_evaluations,
        "onnx_export": onnx_info,
        "regularization_sweep": reg_sweep,
    }
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[save] metrics JSON: {metrics_path}")


if __name__ == "__main__":
    main()
