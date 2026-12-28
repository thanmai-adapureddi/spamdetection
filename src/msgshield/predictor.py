"""High-level inference and explainability service."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from msgshield.config import ProjectConfig, load_config
from msgshield.explain import (
    TermContribution,
    build_explanation_summary,
    build_highlighted_html,
    compute_token_contributions,
)
from msgshield.preprocessing import clean_text
from msgshield.signals import SignalDetection, compute_signal_score, detect_risk_signals


@dataclass(frozen=True)
class AnalysisResult:
    """Complete structured output for a single analyzed message."""

    raw_text: str
    cleaned_text: str
    is_spam: bool
    label: str
    risk_tier: str
    ml_probability: float
    signal_score: float
    threshold: float
    signals: list[SignalDetection]
    contributions: list[TermContribution]
    top_spam_terms: list[TermContribution]
    top_ham_terms: list[TermContribution]
    highlighted_html: str
    summary_bullets: list[str]


class SpamAnalyzer:
    """Loads the trained pipeline and produces explainable spam predictions."""

    def __init__(self, pipeline: Pipeline, config: ProjectConfig | None = None) -> None:
        self.pipeline = pipeline
        self.config = config or load_config()

    @classmethod
    def from_artifacts(cls, config: ProjectConfig | None = None) -> SpamAnalyzer:
        """Instantiate an analyzer from the persisted model artifact."""
        cfg = config or load_config()
        if not cfg.model_artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {cfg.model_artifact_path}. "
                "Run `python scripts/train.py` first."
            )
        pipeline = joblib.load(cfg.model_artifact_path)
        return cls(pipeline=pipeline, config=cfg)

    def _risk_tier(self, probability: float, signals: list[SignalDetection]) -> str:
        has_high_signal = any(s.severity == "high" for s in signals)
        if probability >= self.config.moderate_risk_max:
            return "High Risk"
        if probability >= self.config.low_risk_max or (has_high_signal and probability >= 0.25):
            return "Moderate Risk"
        return "Low Risk"

    def analyze(self, message: str, threshold: float | None = None) -> AnalysisResult:
        """Analyze a raw SMS message with ML inference, token attribution, and risk signals."""
        active_threshold = float(
            self.config.default_threshold if threshold is None else threshold
        )
        cleaned = clean_text(message)
        if not cleaned:
            raise ValueError("Message cannot be empty.")

        probability = float(self.pipeline.predict_proba([cleaned])[0][1])
        is_spam = probability >= active_threshold

        # Run heuristic risk signals against original text (preserving line breaks for display)
        signals = detect_risk_signals(message.strip())
        signal_score = compute_signal_score(signals)

        contributions, top_spam, top_ham = compute_token_contributions(
            self.pipeline,
            cleaned,
            top_k=self.config.top_message_terms,
        )

        highlighted_html = build_highlighted_html(message.strip(), contributions, signals)
        summary_bullets = build_explanation_summary(
            is_spam=is_spam,
            probability=probability,
            threshold=active_threshold,
            signals=signals,
            top_spam_terms=top_spam,
            top_ham_terms=top_ham,
        )

        return AnalysisResult(
            raw_text=message.strip(),
            cleaned_text=cleaned,
            is_spam=is_spam,
            label="SPAM" if is_spam else "NOT SPAM",
            risk_tier=self._risk_tier(probability, signals),
            ml_probability=round(probability, 4),
            signal_score=signal_score,
            threshold=active_threshold,
            signals=signals,
            contributions=contributions,
            top_spam_terms=top_spam,
            top_ham_terms=top_ham,
            highlighted_html=highlighted_html,
            summary_bullets=summary_bullets,
        )


def load_metrics(metrics_path: str | Path | None = None) -> dict[str, Any]:
    """Load persisted training metrics JSON for the Model Insights dashboard."""
    cfg = load_config()
    path = Path(metrics_path) if metrics_path else cfg.metrics_artifact_path
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics artifact not found at {path}. Run `python scripts/train.py` first."
        )
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
