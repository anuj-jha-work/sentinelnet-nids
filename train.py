"""Train the bundled forest and export row-split and grouped evaluations."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.datasets import fetch_kddcup99
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "nids_model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
FEATURE_NAMES = ["duration", "src_bytes", "dst_bytes"]
MODEL_VERSION = "RF-v1.0"


def load_kdd_http_dataset(data_home: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load KDD Cup 99 HTTP subset and map targets to binary intrusion labels."""
    resolved_data_home = data_home or os.environ.get("SKLEARN_DATA_HOME") or str(BASE_DIR / ".sklearn_data")
    dataset = fetch_kddcup99(
        subset="http",
        percent10=True,
        random_state=42,
        data_home=resolved_data_home,
    )

    indices = [dataset.feature_names.index(feature) for feature in FEATURE_NAMES]
    X = np.asarray(dataset.data[:, indices], dtype=float)
    y = np.asarray(
        [0 if label == b"normal." else 1 for label in dataset.target],
        dtype=int,
    )
    return X, y


def build_pipeline() -> Pipeline:
    """Create the preprocessing and Random Forest classification pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=60,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def evaluate_grouped(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Evaluate unseen feature tuples while retaining the original rows and labels."""
    tuples, groups = np.unique(X, axis=0, return_inverse=True)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = np.empty_like(y)
    folds = []
    for train_rows, test_rows in splitter.split(X, y, groups):
        model = build_pipeline().fit(X[train_rows], y[train_rows])
        fold_predictions = model.predict(X[test_rows])
        predictions[test_rows] = fold_predictions
        folds.append({
            "test_samples": int(len(test_rows)),
            "positive_samples": int(y[test_rows].sum()),
            "recall": round(float(recall_score(y[test_rows], fold_predictions, zero_division=0)), 6),
        })
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "feature_groups": len(tuples),
        "folds": folds,
        "precision": round(float(precision_score(y, predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(y, predictions, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y, predictions, zero_division=0)), 6),
        "confusion_matrix": {
            "true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp),
        },
    }


def train_and_evaluate(
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    data_home: str | None = None,
) -> dict[str, Any]:
    """Train the NIDS pipeline, evaluate on held-out test data, and persist artifacts."""
    start_time = time.perf_counter()

    X, y = load_kdd_http_dataset(data_home=data_home)

    # Stratified 80/20 split BEFORE fitting StandardScaler to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    # Measure single-packet inference latency benchmark on test samples
    bench_samples = X_test[: min(200, len(X_test))]
    bench_start = time.perf_counter()
    for row in bench_samples:
        pipeline.predict_proba(row.reshape(1, -1))
    avg_single_latency_ms = ((time.perf_counter() - bench_start) / len(bench_samples)) * 1000.0

    # Compute feature summary ranges for normal vs intrusion traffic (useful for telemetry/UI)
    normal_mask = y == 0
    attack_mask = y == 1
    feature_stats: dict[str, dict[str, float]] = {}
    for idx, feat in enumerate(FEATURE_NAMES):
        col = X[:, idx]
        feature_stats[feat] = {
            "min": round(float(np.min(col)), 4),
            "max": round(float(np.max(col)), 4),
            "mean": round(float(np.mean(col)), 4),
            "normal_median": round(float(np.median(col[normal_mask])), 4),
            "attack_median": round(float(np.median(col[attack_mask])), 4),
            "p99": round(float(np.percentile(col, 99)), 4),
        }

    training_duration_sec = time.perf_counter() - start_time

    metrics: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "scikit_learn_version": sklearn.__version__,
        "algorithm": "RandomForestClassifier (n_estimators=60) + StandardScaler",
        "dataset": "KDD Cup 99 (subset='http', percent10=True)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_duration_sec": round(training_duration_sec, 3),
        "features": FEATURE_NAMES,
        "dataset_summary": {
            "total_samples": int(len(y)),
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
            "normal_samples": int(np.sum(normal_mask)),
            "attack_samples": int(np.sum(attack_mask)),
            "attack_ratio": round(float(np.mean(y)), 6),
        },
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 6),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 6),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 6),
        },
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "benchmark_latency_ms": round(avg_single_latency_ms, 3),
        "grouped_evaluation": evaluate_grouped(X, y),
        "feature_stats": feature_stats,
    }

    joblib.dump(pipeline, model_path, compress=3)
    metrics["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    return metrics


if __name__ == "__main__":
    data_dir = os.environ.get("SKLEARN_DATA_HOME") or str(BASE_DIR / ".sklearn_data")
    result = train_and_evaluate(data_home=data_dir)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(json.dumps(result["metrics"], indent=2))
    print("Confusion Matrix:", result["confusion_matrix"])
