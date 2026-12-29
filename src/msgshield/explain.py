"""Model explainability: exact token attribution, inline HTML highlighting, and summaries."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from msgshield.signals import SignalDetection


@dataclass(frozen=True)
class TermContribution:
    """Single TF-IDF term's signed contribution toward spam (+) or ham (-)."""

    term: str
    tfidf_weight: float
    coefficient: float
    contribution: float
    direction: str  # "spam" | "ham"


def compute_token_contributions(
    pipeline: Pipeline,
    text: str,
    top_k: int = 10,
) -> tuple[list[TermContribution], list[TermContribution], list[TermContribution]]:
    """Compute exact linear attribution (tfidf_value * coef) for every active term in text.

    Returns (all_contributions, top_spam_terms, top_ham_terms).
    """
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]

    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]

    contributions: list[TermContribution] = []
    for idx, val in zip(vec.indices, vec.data, strict=False):
        coef = float(coefs[idx])
        contrib = float(val * coef)
        if abs(contrib) < 1e-6:
            continue
        contributions.append(
            TermContribution(
                term=str(feature_names[idx]),
                tfidf_weight=round(float(val), 4),
                coefficient=round(coef, 4),
                contribution=round(contrib, 4),
                direction="spam" if contrib > 0 else "ham",
            )
        )

    contributions.sort(key=lambda c: abs(c.contribution), reverse=True)
    spam_terms = sorted(
        (c for c in contributions if c.contribution > 0),
        key=lambda c: c.contribution,
        reverse=True,
    )[:top_k]
    ham_terms = sorted(
        (c for c in contributions if c.contribution < 0),
        key=lambda c: c.contribution,
    )[:top_k]

    return contributions, spam_terms, ham_terms


def _build_term_spans(
    text: str,
    contributions: list[TermContribution],
) -> list[tuple[int, int, str, float, str]]:
    """Locate case-insensitive token/bigram spans for model contributions.

    Returns list of (start, end, kind, priority, tooltip).
    """
    items: list[tuple[int, int, str, float, str]] = []
    # Prefer longer n-grams first at higher weight
    sorted_terms = sorted(contributions, key=lambda c: (len(c.term.split()), abs(c.contribution)), reverse=True)
    for item in sorted_terms:
        parts = [re.escape(p) for p in item.term.split()]
        pattern = r"(?i)(?<!\w)" + r"\s+".join(parts) + r"(?!\w)"
        kind = "spam_term" if item.contribution > 0 else "ham_term"
        sign = "+" if item.contribution > 0 else ""
        label = "SPAM cue" if item.contribution > 0 else "HAM cue"
        tooltip = f"{label}: '{item.term}' (contribution {sign}{item.contribution:.3f}, weight {item.coefficient:.2f})"
        priority = abs(item.contribution)
        for match in re.finditer(pattern, text):
            items.append((match.start(), match.end(), kind, priority, tooltip))
    return items


def build_highlighted_html(
    text: str,
    contributions: list[TermContribution],
    signals: list[SignalDetection],
) -> str:
    """Render safe HTML with inline shaded highlights for model cues and risk-signal spans."""
    if not text:
        return ""

    n = len(text)
    # Track per-character best ML highlight and optional heuristic signal flag
    ml_kind: list[str | None] = [None] * n
    ml_score: list[float] = [0.0] * n
    ml_tip: list[str] = [""] * n

    sig_tip: list[str] = [""] * n
    sig_sev: list[str | None] = [None] * n
    sev_rank = {"high": 3, "medium": 2, "low": 1}

    for start, end, kind, priority, tooltip in _build_term_spans(text, contributions):
        for i in range(max(0, start), min(n, end)):
            if priority > ml_score[i]:
                ml_score[i] = priority
                ml_kind[i] = kind
                ml_tip[i] = tooltip

    for sig in signals:
        rank = sev_rank.get(sig.severity, 1)
        tip = f"Risk signal [{sig.severity.upper()}]: {sig.label}"
        for start, end in sig.spans:
            for i in range(max(0, start), min(n, end)):
                current_rank = sev_rank.get(sig_sev[i] or "", 0)
                for col, (label, text) in zip(sample_cols, SAMPLE_MESSAGES.items(), strict=False):
                    sig_sev[i] = sig.severity
                    sig_tip[i] = tip

    # Group contiguous runs with identical styling key
    chunks: list[str] = []
    idx = 0
    while idx < n:
        key = (ml_kind[idx], ml_tip[idx], sig_sev[idx], sig_tip[idx])
        end = idx + 1
        while end < n and (ml_kind[end], ml_tip[end], sig_sev[end], sig_tip[end]) == key:
            end += 1

        segment = html.escape(text[idx:end]).replace("\n", "<br>")
        mk, mt, ss, st = key
        if mk is None and ss is None:
            chunks.append(segment)
        else:
            classes = ["ms-tok"]
            if mk == "spam_term":
                classes.append("ms-spam")
            elif mk == "ham_term":
                classes.append("ms-ham")
            if ss == "high":
                classes.append("ms-sig-high")
            elif ss == "medium":
                classes.append("ms-sig-med")
            elif ss == "low":
                classes.append("ms-sig-low")

            tips = [t for t in (st, mt) if t]
            title_attr = html.escape(" • ".join(tips), quote=True)
            chunks.append(f'<span class="{" ".join(classes)}" title="{title_attr}">{segment}</span>')

        idx = end

    return "".join(chunks)


def build_explanation_summary(
    is_spam: bool,
    probability: float,
    threshold: float,
    signals: list[SignalDetection],
    top_spam_terms: list[TermContribution],
    top_ham_terms: list[TermContribution],
) -> list[str]:
    """Generate concise, human-readable bullets explaining why the message got its verdict."""
    pct = probability * 100
    thresh_pct = threshold * 100
    verdict = "SPAM" if is_spam else "NOT SPAM (HAM)"
    bullets = [
        f"The ML model estimates a **{pct:.1f}%** chance of spam against your active decision threshold of **{thresh_pct:.0f}%**, classifying this message as **{verdict}**."
    ]

    if top_spam_terms:
        terms = ", ".join(f"`{t.term}`" for t in top_spam_terms[:4])
        bullets.append(f"Strongest **spam-pushing** terms detected by the model: {terms}.")
    if top_ham_terms:
        terms = ", ".join(f"`{t.term}`" for t in top_ham_terms[:4])
        bullets.append(f"Strongest **ham-pushing** (everyday language) terms: {terms}.")

    if signals:
        high = [s.label for s in signals if s.severity == "high"]
        med = [s.label for s in signals if s.severity == "medium"]
        if high:
            bullets.append(f"**High-severity risk signals** triggered: {', '.join(high)}.")
        elif med:
            bullets.append(f"**Medium-severity risk signals** triggered: {', '.join(med)}.")
        else:
            labels = ", ".join(s.label for s in signals)
            bullets.append(f"**Low-severity style cues** detected: {labels}.")
    else:
        bullets.append("No heuristic phishing or promotional risk signals (URLs, phone numbers, prize bait, urgency) were detected.")

    return bullets


def extract_global_top_terms(pipeline: Pipeline, top_n: int = 20) -> dict[str, list[dict[str, Any]]]:
    """Extract the highest-weighted global spam and ham features from the linear model."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]

    spam_idx = np.argsort(coefs)[::-1][:top_n]
    ham_idx = np.argsort(coefs)[:top_n]

    return {
        "spam": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in spam_idx
        ],
        "ham": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in ham_idx
        ],
    }
