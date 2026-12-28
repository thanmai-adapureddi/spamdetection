"""Dataset loading, validation, summary statistics, and splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from msgshield.preprocessing import clean_text

LABEL_MAP = {"ham": 0, "spam": 1}


def load_sms_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load and validate the tab-separated SMS Spam Collection file."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="latin-1",
        keep_default_na=False,
    )
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(LABEL_MAP)].copy()
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].copy()
    df["target"] = df["label"].map(LABEL_MAP).astype(int)
    df["char_count"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().map(len)
    return df.reset_index(drop=True)


def dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute compact descriptive statistics for dashboards and reports."""
    counts = df["label"].value_counts().to_dict()
    ham_count = int(counts.get("ham", 0))
    spam_count = int(counts.get("spam", 0))
    total = int(len(df))
    duplicates = int(df.duplicated(subset=["label", "text"]).sum())

    avg_chars = df.groupby("label")["char_count"].mean().round(1).to_dict()
    avg_words = df.groupby("label")["word_count"].mean().round(1).to_dict()

    return {
        "total_messages": total,
        "ham_count": ham_count,
        "spam_count": spam_count,
        "spam_ratio": round(spam_count / total, 4) if total else 0.0,
        "duplicate_rows": duplicates,
        "avg_char_count": {k: float(v) for k, v in avg_chars.items()},
        "avg_word_count": {k: float(v) for k, v in avg_words.items()},
    }


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create a stratified train/test split."""
    return train_test_split(
        df["text"],
        df["target"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"],
    )
