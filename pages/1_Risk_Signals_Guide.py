"""Risk Signals Guide: Interactive reference for MsgShield heuristic detectors."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from msgshield.signals import (  # noqa: E402
    SIGNAL_CATALOG,
    compute_signal_score,
    detect_risk_signals,
    signal_catalog_as_dicts,
)
from msgshield.ui import inject_styles, render_hero, render_signal_card  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="Risk Signals Guide — MsgShield",
        page_icon="🚦",
        layout="wide",
    )
    inject_styles()
    render_hero(
        "🚦 Risk Signals Guide",
        "Reference catalog for every heuristic cue MsgShield checks alongside the machine learning model.",
    )

    st.markdown(
        """
        MsgShield separates **statistical text classification** (what words correlate with spam in the dataset)
        from **rule-based risk signals** (structural phishing indicators like URLs, phone numbers, obfuscation, and urgency).
        Showing both helps users understand *why* a message looks suspicious—even when attackers swap wording to evade a model.
        """
    )

    st.markdown("### Signal Catalog")
    df_catalog = pd.DataFrame(signal_catalog_as_dicts())
    st.dataframe(df_catalog, width="stretch", hide_index=True)

    st.markdown("### Detailed Signal Breakdown")
    cols = st.columns(2)
    for idx, spec in enumerate(SIGNAL_CATALOG):
        sev_class = {
            "high": "ms-pill-high",
            "medium": "ms-pill-med",
            "low": "ms-pill-low",
        }[spec.severity]
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="ms-signal-card">
                  <div class="ms-signal-title">
                    {spec.label}
                    <span class="ms-pill {sev_class}">{spec.severity.upper()} • +{spec.weight:.2f}</span>
                  </div>
                  <div class="ms-signal-desc">{spec.why_it_matters}</div>
                  <div><span class="ms-chip">{spec.example}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("### Rule-Only Signal Tester")
    sample = st.text_input(
        "Test any phrase against the heuristic detectors (updates instantly):",
        value="URGENT! Claim your £500 gift card at bit.ly/claim-now!!",
    )
    if sample.strip():
        matches = detect_risk_signals(sample)
        score = compute_signal_score(matches)
        st.metric("Combined Heuristic Signal Score", f"{score * 100:.0f} / 100")
        if matches:
            for sig in matches:
                render_signal_card(sig)
        else:
            st.success("No heuristic risk signals matched.")


if __name__ == "__main__":
    main()
