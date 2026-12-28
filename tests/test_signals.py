"""Tests for heuristic risk signal detectors."""

from __future__ import annotations

from msgshield.signals import compute_signal_score, detect_risk_signals, signal_catalog_as_dicts


def test_clean_message_triggers_no_signals() -> None:
    detections = detect_risk_signals("Hey, are we still grabbing lunch at noon?")
    assert detections == []
    assert compute_signal_score(detections) == 0.0


def test_phishing_message_triggers_expected_signals() -> None:
    msg = (
        "URGENT Security Alert! Your bank account is suspended. "
        "Verify your password immediately at bit.ly/verify-now!!"
    )
    ids = {d.signal_id for d in detect_risk_signals(msg)}
    assert "url_link" in ids
    assert "credential_request" in ids
    assert "urgency_pressure" in ids
    assert "excessive_punctuation" in ids
    assert compute_signal_score(detect_risk_signals(msg)) >= 0.6


def test_prize_and_shortcode_detection() -> None:
    msg = "CONGRATULATIONS! You WON £1000 cash prize. Text WIN to 87121 or call 0800-123-4567"
    detections = detect_risk_signals(msg)
    ids = {d.signal_id for d in detections}
    assert "currency_prize" in ids
    assert "phone_shortcode" in ids


def test_obfuscation_detection() -> None:
    msg = "Fr33 c@sh reward waiting, cl!ck here today!"
    ids = {d.signal_id for d in detect_risk_signals(msg)}
    assert "obfuscation" in ids


def test_signal_score_capped_at_one() -> None:
    msg = (
        "URGENT FINAL NOTICE!! You WON £5000 fr33 c@sh! "
        "Verify your password now at bit.ly/scam and call 0800-999-8888. "
        "CLICK HERE REPLY YES STOP"
    )
    score = compute_signal_score(detect_risk_signals(msg))
    assert 0.0 <= score <= 1.0


def test_signal_catalog_schema() -> None:
    rows = signal_catalog_as_dicts()
    assert len(rows) >= 8
    for row in rows:
        assert {"Signal", "ID", "Severity", "Weight", "Description", "Why It Matters", "Example"} <= set(row.keys())
