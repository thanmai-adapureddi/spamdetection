"""Training, evaluation, and artifact persistence pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from msgshield.config import ProjectConfig, load_config
from msgshield.data import dataset_summary, load_sms_dataset, split_dataset
from msgshield.explain import extract_global_top_terms


def build_pipeline(training_cfg: dict[str, Any]) -> Pipeline:
    """Create the interpretable TF-IDF + Logistic Regression pipeline."""
    tfidf_cfg = training_cfg["tfidf"]
    clf_cfg = training_cfg["classifier"]

    ngram_low, ngram_high = tfidf_cfg["ngram_range"]
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(int(ngram_low), int(ngram_high)),
                    min_df=int(tfidf_cfg["min_df"]),
                    max_df=float(tfidf_cfg["max_df"]),
                    max_features=int(tfidf_cfg["max_features"]),
                    sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
                    stop_words=tfidf_cfg.get("stop_words"),
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=float(clf_cfg["C"]),
                    max_iter=int(clf_cfg["max_iter"]),
                    class_weight=clf_cfg.get("class_weight"),
                    random_state=int(training_cfg["random_state"]),
                ),
            ),
        ]
    )


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    indices = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 4) for i in indices], [round(float(y[i]), 4) for i in indices]


def _threshold_sweep(y_true: np.ndarray, y_proba: np.ndarray) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for threshold in np.round(np.arange(0.10, 0.91, 0.05), 2):
        preds = (y_proba >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": round(float(accuracy_score(y_true, preds)), 4),
                "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            }
        )
    return rows


def train_and_save(config: ProjectConfig | None = None) -> dict[str, Any]:
    """Train the MsgShield model, evaluate it, and save model + metrics artifacts."""
    cfg = config or load_config()
    df = load_sms_dataset(cfg.raw_data_path)
    summary = dataset_summary(df)

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        test_size=float(cfg.training["test_size"]),
        random_state=int(cfg.training["random_state"]),
    )

    pipeline = build_pipeline(cfg.training)
    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= cfg.default_threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fpr_s, tpr_s = _downsample_curve(fpr, tpr)

    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_proba)
    pr_rec_s, pr_prec_s = _downsample_curve(pr_rec[::-1], pr_prec[::-1])

    metrics: dict[str, Any] = {
        "model_name": "TF-IDF (1–2 n-gram) + Logistic Regression",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "default_threshold": cfg.default_threshold,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "vocabulary_size": int(len(pipeline.named_steps["tfidf"].vocabulary_)),
        "dataset": summary,
        "scores": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        },
        "confusion_matrix": cm,
        "roc_curve": {"fpr": fpr_s, "tpr": tpr_s},
        "pr_curve": {"recall": pr_rec_s, "precision": pr_prec_s},
        "threshold_sweep": _threshold_sweep(y_test.to_numpy(), y_proba),
        "global_top_terms": extract_global_top_terms(pipeline, top_n=cfg.top_global_terms),
    }

    cfg.model_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, cfg.model_artifact_path)

    cfg.metrics_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.metrics_artifact_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return metrics
