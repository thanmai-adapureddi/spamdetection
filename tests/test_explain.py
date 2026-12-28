"""Tests for token attribution, HTML highlighting, and summary generation."""

from __future__ import annotations

from msgshield.explain import (
    build_explanation_summary,
    build_highlighted_html,
    compute_token_contributions,
    extract_global_top_terms,
)
from msgshield.predictor import SpamAnalyzer
from msgshield.signals import detect_risk_signals


def test_token_contributions_and_global_terms() -> None:
    analyzer = SpamAnalyzer.from_artifacts()
    text = "Free cash prize! Call now to claim your £1000 reward"
    all_c, top_spam, top_ham = compute_token_contributions(analyzer.pipeline, text, top_k=5)
    assert len(all_c) > 0
    assert len(top_spam) > 0
    assert all(t.contribution > 0 for t in top_spam)
    assert all(t.contribution < 0 for t in top_ham)

    global_terms = extract_global_top_terms(analyzer.pipeline, top_n=10)
    assert len(global_terms["spam"]) == 10
    assert len(global_terms["ham"]) == 10


def test_highlighted_html_escapes_script_tags() -> None:
    analyzer = SpamAnalyzer.from_artifacts()
    malicious = "<script>alert('xss')</script> Free prize claim now!"
    contribs, _, _ = compute_token_contributions(analyzer.pipeline, malicious)
    signals = detect_risk_signals(malicious)
    rendered = build_highlighted_html(malicious, contribs, signals)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_explanation_summary_contains_verdict_and_threshold() -> None:
    bullets = build_explanation_summary(
        is_spam=True,
        probability=0.91,
        threshold=0.50,
        signals=detect_risk_signals("Claim £500 at bit.ly/now"),
        top_spam_terms=[],
        top_ham_terms=[],
    )
    joined = " ".join(bullets)
    assert "91.0%" in joined
    assert "50%" in joined
    assert "SPAM" in joined
