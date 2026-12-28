"""CLI entrypoint to train the MsgShield spam classifier and export metrics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msgshield.config import load_config  # noqa: E402
from msgshield.train_pipeline import train_and_save  # noqa: E402


def main() -> None:
    cfg = load_config()
    print(f"Training {cfg.app_name} using dataset: {cfg.raw_data_path}")
    metrics = train_and_save(cfg)
    scores = metrics["scores"]
    ds = metrics["dataset"]

    print(
        f"Dataset: {ds['total_messages']} messages "
        f"(ham={ds['ham_count']}, spam={ds['spam_count']}, duplicates={ds['duplicate_rows']})"
    )
    print(
        f"Split: train={metrics['train_size']}, test={metrics['test_size']}, "
        f"vocab={metrics['vocabulary_size']}"
    )
    print(
        "Metrics @ threshold "
        f"{metrics['default_threshold']:.2f}: "
        f"acc={scores['accuracy']:.4f} | "
        f"prec={scores['precision']:.4f} | "
        f"rec={scores['recall']:.4f} | "
        f"f1={scores['f1']:.4f} | "
        f"roc_auc={scores['roc_auc']:.4f} | "
        f"pr_auc={scores['pr_auc']:.4f}"
    )
    print(f"Saved model -> {cfg.model_artifact_path}")
    print(f"Saved metrics -> {cfg.metrics_artifact_path}")


if __name__ == "__main__":
    main()
