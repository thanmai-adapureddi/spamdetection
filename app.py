"""MsgShield: Main Streamlit page for explainable SMS spam analysis."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from msgshield.config import load_config  # noqa: E402
from msgshield.predictor import SpamAnalyzer  # noqa: E402
from msgshield.ui import (  # noqa: E402
    build_contribution_chart,
    build_risk_gauge,
    inject_styles,
    render_hero,
    render_signal_card,
)

SAMPLE_MESSAGES: dict[str, str] = {
    "Prize Scam": (
        "CONGRATULATIONS! You WON a £1,000 cash prize!! "
        "Claim now by calling 0800-123-4567 or text WIN to 87121. Expires today only!"
    ),
    "Bank Phishing": (
        "URGENT Security Alert: Your bank account has been suspended due to unusual activity. "
        "Verify your password immediately at bit.ly/verify-acct-now"
    ),
    "Obfuscated Promo": (
        "Fr33 c@sh voucher waiting! Cl!ck here http://win-rewards.vip to redeem $500 bonus. "
        "Reply STOP to unsubscribe."
    ),
    "Legit Friend Text": (
        "Hey! Are we still meeting for coffee around 5pm near the library? "
        "Let me know if you're running late."
    ),
    "Legit Reminder": (
        "Just checking in—did you get a chance to review the notes from today's meeting? "
        "We can finish the slides tomorrow morning."
    ),
}


@st.cache_resource(show_spinner="Loading MsgShield model...")
def get_analyzer() -> SpamAnalyzer:
    return SpamAnalyzer.from_artifacts()


def _init_session_state(default_threshold: float) -> None:
    st.session_state.setdefault("message_input", "")
    st.session_state.setdefault("threshold", default_threshold)
    st.session_state.setdefault("run_analysis", False)


def _set_sample(text: str) -> None:
    st.session_state["message_input"] = text
    st.session_state["run_analysis"] = True


def _set_threshold(value: float) -> None:
    st.session_state["threshold"] = value


def main() -> None:
    cfg = load_config()
    st.set_page_config(
        page_title=f"{cfg.app_name} — {cfg.app_subtitle}",
        page_icon="🛡️",
        layout="wide",
    )
    inject_styles()
    _init_session_state(cfg.default_threshold)

    # Sidebar controls
    with st.sidebar:
        st.markdown(f"### 🛡️ {cfg.app_name}")
        st.caption(cfg.app_subtitle)
        st.divider()

        st.markdown("#### Decision Threshold")
        threshold = st.slider(
            "Spam probability cutoff",
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            key="threshold",
            help="Messages with ML probability at or above this cutoff are classified as SPAM.",
        )
        p1, p2, p3 = st.columns(3)
        p1.button("Strict", on_click=_set_threshold, args=(0.35,), width="stretch")
        p2.button("Balanced", on_click=_set_threshold, args=(0.50,), width="stretch")
        p3.button("Lenient", on_click=_set_threshold, args=(0.70,), width="stretch")

        st.divider()
        st.markdown("#### Highlight Legend")
        st.markdown(
            """
            - <span class="ms-tok ms-spam">Spam-pushing term</span> (ML cue)
            - <span class="ms-tok ms-ham">Ham-pushing term</span> (ML cue)
            - <span class="ms-tok ms-sig-high">Dashed red underline</span> (High-severity signal)
            - <span class="ms-tok ms-sig-med">Dashed amber underline</span> (Medium-severity signal)
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption("Hover over any highlighted token in the analysis output to inspect its exact score.")

    render_hero(
        f"🛡️ {cfg.app_name}",
        "Explainable SMS spam detection combining interpretable ML token attribution with rule-based risk signals.",
    )

    try:
        analyzer = get_analyzer()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python scripts/train.py` in your terminal, then refresh this page.")
        st.stop()

    # Sample presets
    st.markdown("**Try a sample message:**")
    sample_cols = st.columns(len(SAMPLE_MESSAGES))
    for col, (label, text) in zip(sample_cols, SAMPLE_MESSAGES.items()):
        col.button(label, on_click=_set_sample, args=(text,), width="stretch")

    # Message input area
    message = st.text_area(
        "SMS message to analyze",
        key="message_input",
        height=125,
        placeholder="Paste or type any SMS / text message here...",
    )

    action_col1, action_col2, _ = st.columns([1.4, 1.0, 4.6])
    analyze_clicked = action_col1.button("Analyze Message", type="primary", width="stretch")
    if action_col2.button("Clear", width="stretch"):
        st.session_state["message_input"] = ""
        st.session_state["run_analysis"] = False
        st.rerun()

    should_run = analyze_clicked or (st.session_state.get("run_analysis", False) and bool(message.strip()))
    if analyze_clicked and not message.strip():
        st.warning("Please enter an SMS message before running analysis.")
        return

    if not should_run:
        st.markdown(
            """
            <div class="ms-card-note">
              <strong>How MsgShield explains every prediction</strong><br>
              1. <b>Confidence Meter</b> — shows calibrated spam probability against your chosen decision threshold.<br>
              2. <b>Inline Highlighting</b> — flags spam- and ham-driving words plus heuristic phishing cues directly inside the text.<br>
              3. <b>Per-Term Attribution</b> — breaks down the exact linear contribution of each word and phrase in the message.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.session_state["run_analysis"] = True
    result = analyzer.analyze(message, threshold=threshold)

    # Verdict banner
    tier_pill = {
        "High Risk": "ms-pill-high",
        "Moderate Risk": "ms-pill-med",
        "Low Risk": "ms-pill-low",
    }[result.risk_tier]
    verdict_class = "ms-verdict-spam" if result.is_spam else "ms-verdict-ham"
    verdict_icon = "🚨" if result.is_spam else "✅"

    st.markdown(
        f"""
        <div class="{verdict_class}">
          <p class="ms-verdict-title">
            {verdict_icon} Verdict: {result.label}
            <span class="ms-pill {tier_pill}">{result.risk_tier}</span>
          </p>
          <p class="ms-verdict-sub">
            ML spam probability: <strong>{result.ml_probability * 100:.1f}%</strong>
            (cutoff: {result.threshold * 100:.0f}%) &nbsp;•&nbsp;
            Heuristic signal score: <strong>{result.signal_score * 100:.0f}/100</strong>
            &nbsp;•&nbsp;
            Signals triggered: <strong>{len(result.signals)}</strong>
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ML Spam Probability", f"{result.ml_probability * 100:.1f}%")
    k2.metric("Risk Signal Score", f"{result.signal_score * 100:.0f} / 100")
    k3.metric("Signals Triggered", str(len(result.signals)))
    k4.metric("Active Words Matched", str(len(result.contributions)))

    # Gauge + Summary row
    left, right = st.columns([1.0, 1.35])
    with left:
        st.plotly_chart(
            build_risk_gauge(result.ml_probability, result.threshold),
            width="stretch",
        )
    with right:
        st.markdown("#### Why this verdict?")
        for bullet in result.summary_bullets:
            st.markdown(f"- {bullet}")

    # Inline Highlighted Message
    st.markdown("#### Highlighted Message Inspection")
    st.markdown(
        f'<div class="ms-highlight-box">{result.highlighted_html}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="ms-legend">
          <span><span class="ms-tok ms-spam">word</span> pushes toward SPAM</span>
          <span><span class="ms-tok ms-ham">word</span> pushes toward HAM</span>
          <span><span class="ms-tok ms-sig-high">span</span> high-severity risk signal</span>
          <span><span class="ms-tok ms-sig-med">span</span> medium-severity risk signal</span>
          <span><span class="ms-tok ms-sig-low">span</span> low-severity style cue</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    # Signals & Token Contributions side by side
    sig_col, attr_col = st.columns([1.0, 1.35])
    with sig_col:
        st.markdown("#### Triggered Risk Signals")
        if result.signals:
            for sig in result.signals:
                render_signal_card(sig)
        else:
            st.success("No heuristic risk signals triggered on this message.")

    with attr_col:
        st.markdown("#### Top Contributing Terms")
        if result.contributions:
            st.plotly_chart(
                build_contribution_chart(result.contributions, max_items=12),
                width="stretch",
            )
        else:
            st.info("No known vocabulary terms from the training set were found in this message.")

    # Full expandable token attribution table
    with st.expander("View detailed token-level attribution table"):
        if result.contributions:
            df_contrib = pd.DataFrame(
                [
                    {
                        "Term": c.term,
                        "Direction": c.direction.upper(),
                        "TF-IDF Weight": c.tfidf_weight,
                        "Model Coefficient": c.coefficient,
                        "Contribution": c.contribution,
                    }
                    for c in result.contributions
                ]
            )
            st.dataframe(df_contrib, width="stretch", hide_index=True)
        else:
            st.write("No active TF-IDF terms matched.")


if __name__ == "__main__":
    main()
