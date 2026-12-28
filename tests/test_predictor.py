"""Integration tests for the SpamAnalyzer service and persisted metrics."""

from __future__ import annotations

import pytest

from msgshield.predictor import SpamAnalyzer, load_metrics


def test_analyzer_rejects_empty_message() -> None:
    analyzer = SpamAnalyzer.from_artifacts()
    with pytest.raises(ValueError):
        analyzer.analyze("   \n\t ")


def test_analyzer_distinguishes_spam_and_ham() -> None:
    analyzer = SpamAnalyzer.from_artifacts()

    spam_res = analyzer.analyze(
        "CONGRATULATIONS! You WON a £1,000 cash prize! Text WIN to 87121 or call 0800-123-4567"
    )
    assert spam_res.is_spam is True
    assert spam_res.label == "SPAM"
    assert spam_res.ml_probability > 0.70
    assert spam_res.risk_tier == "High Risk"
    assert len(spam_res.signals) >= 2
    assert len(spam_res.summary_bullets) >= 2

    ham_res = analyzer.analyze("Hey, I'll be home around 7pm. Want me to pick up dinner?")
    assert ham_res.is_spam is False
    assert ham_res.label == "NOT SPAM"
    assert ham_res.ml_probability < 0.35
    assert ham_res.risk_tier == "Low Risk"


def test_threshold_override_changes_decision() -> None:
    analyzer = SpamAnalyzer.from_artifacts()
    msg = "Reminder: your appointment is tomorrow at 10am."
    low_thresh = analyzer.analyze(msg, threshold=0.001)
    high_thresh = analyzer.analyze(msg, threshold=0.999)
    assert low_thresh.is_spam is True
    assert high_thresh.is_spam is False


def test_metrics_artifact_is_valid() -> None:
    metrics = load_metrics()
    assert metrics["scores"]["accuracy"] >= 0.95
    assert metrics["scores"]["roc_auc"] >= 0.95
    assert len(metrics["confusion_matrix"]) == 2
    assert len(metrics["threshold_sweep"]) > 5
    assert len(metrics["global_top_terms"]["spam"]) >= 10
