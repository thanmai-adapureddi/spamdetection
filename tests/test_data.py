"""Tests for dataset loading, summary, and stratified splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from msgshield.config import load_config
from msgshield.data import dataset_summary, load_sms_dataset, split_dataset


def test_load_sms_dataset_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_sms_dataset(tmp_path / "missing.tsv")


def test_load_and_summarize_dataset() -> None:
    cfg = load_config()
    df = load_sms_dataset(cfg.raw_data_path)
    assert len(df) > 5000
    assert set(df.columns) >= {"label", "text", "target", "char_count", "word_count"}
    assert set(df["target"].unique()) == {0, 1}

    summary = dataset_summary(df)
    assert summary["total_messages"] == len(df)
    assert summary["ham_count"] + summary["spam_count"] == len(df)
    assert 0.0 < summary["spam_ratio"] < 0.5


def test_split_dataset_is_stratified() -> None:
    cfg = load_config()
    df = load_sms_dataset(cfg.raw_data_path)
    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.2, random_state=42)
    assert len(X_train) + len(X_test) == len(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.005
