"""Shared UI helpers, styling, and Plotly chart builders for the Streamlit app."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from msgshield.explain import TermContribution
from msgshield.signals import SignalDetection

CUSTOM_CSS = """
<style>
  .block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
  }

  .ms-hero {
    background: linear-gradient(135deg, #0F172A 0%, #0F766E 100%);
    color: #F8FAFC;
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.10);
  }
  .ms-hero h1 {
    margin: 0 0 0.3rem 0;
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FFFFFF;
  }
  .ms-hero p {
    margin: 0;
    font-size: 0.98rem;
    color: #CCFBF1;
  }

  .ms-verdict-spam {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-left: 6px solid #DC2626;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
  }
  .ms-verdict-ham {
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 6px solid #0F766E;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
  }
  .ms-verdict-title {
    font-size: 1.35rem;
    font-weight: 700;
    margin: 0;
    color: #0F172A;
  }
  .ms-verdict-sub {
    font-size: 0.90rem;
    color: #475569;
    margin: 0.25rem 0 0 0;
  }

  .ms-pill {
    display: inline-block;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-left: 0.45rem;
    vertical-align: middle;
  }
  .ms-pill-high { background: #FEE2E2; color: #991B1B; }
  .ms-pill-med  { background: #FEF3C7; color: #92400E; }
  .ms-pill-low  { background: #DCFCE7; color: #166534; }
  .ms-pill-info { background: #E0F2FE; color: #075985; }

  .ms-highlight-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem 1.3rem;
    font-size: 1.04rem;
    line-height: 1.9;
    color: #0F172A;
    word-wrap: break-word;
  }
  .ms-tok {
    padding: 0.1rem 0.26rem;
    border-radius: 5px;
    cursor: help;
    transition: opacity 0.15s ease;
  }
  .ms-spam {
    background: rgba(239, 68, 68, 0.18);
    color: #7F1D1D;
    font-weight: 600;
  }
  .ms-ham {
    background: rgba(15, 118, 110, 0.15);
    color: #134E4A;
    font-weight: 500;
  }
  .ms-sig-high {
    border-bottom: 2.5px dashed #DC2626;
  }
  .ms-sig-med {
    border-bottom: 2.5px dashed #D97706;
  }
  .ms-sig-low {
    border-bottom: 2px dotted #64748B;
  }

  .ms-signal-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.78rem 0.95rem;
    margin-bottom: 0.55rem;
  }
  .ms-signal-title {
    font-weight: 600;
    font-size: 0.94rem;
    color: #0F172A;
    margin-bottom: 0.2rem;
  }
  .ms-signal-desc {
    font-size: 0.84rem;
    color: #475569;
    margin-bottom: 0.35rem;
  }
  .ms-chip {
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
    background: #F1F5F9;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 0.1rem 0.42rem;
    margin: 0.1rem 0.25rem 0.1rem 0;
  }
  .ms-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.9rem;
    font-size: 0.82rem;
    color: #475569;
    margin-top: 0.65rem;
  }
  .ms-card-note {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
  }
</style>
"""


def inject_styles() -> None:
    """Apply MsgShield custom CSS theme."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    """Render the top banner header."""
    st.markdown(
        f"""
        <div class="ms-hero">
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_signal_card(sig: SignalDetection) -> None:
    """Render a compact card for one detected risk signal."""
    sev_class = {
        "high": "ms-pill-high",
        "medium": "ms-pill-med",
        "low": "ms-pill-low",
    }.get(sig.severity, "ms-pill-info")
    chips = "".join(f'<span class="ms-chip">{html.escape(m)}</span>' for m in sig.matches[:6])
    st.markdown(
        f"""
        <div class="ms-signal-card">
          <div class="ms-signal-title">
            {html.escape(sig.label)}
            <span class="ms-pill {sev_class}">{sig.severity.upper()}</span>
          </div>
          <div class="ms-signal-desc">{html.escape(sig.description)}</div>
          <div>{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_risk_gauge(probability: float, threshold: float) -> go.Figure:
    """Build a Plotly gauge displaying spam probability and the decision threshold marker."""
    pct = probability * 100
    thresh_pct = threshold * 100
    bar_color = "#DC2626" if probability >= threshold else ("#D97706" if probability >= 0.35 else "#0F766E")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 36, "color": "#0F172A"}},
            title={"text": "Spam Probability", "font": {"size": 15, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 35], "color": "#ECFDF5"},
                    {"range": [35, 65], "color": "#FFFBEB"},
                    {"range": [65, 100], "color": "#FEF2F2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.85,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=255,
        margin={"l": 24, "r": 24, "t": 44, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_contribution_chart(contributions: list[TermContribution], max_items: int = 12) -> go.Figure:
    """Build a diverging horizontal bar chart of top signed term contributions."""
    top = sorted(contributions, key=lambda c: abs(c.contribution), reverse=True)[:max_items]
    top = sorted(top, key=lambda c: c.contribution)

    terms = [c.term for c in top]
    values = [c.contribution for c in top]
    colors = ["#DC2626" if v > 0 else "#0F766E" for v in values]
    labels = [f"{v:+.3f}" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=terms,
            orientation="h",
            marker_color=colors,
            text=labels,
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#64748B")
    fig.update_layout(
        title={"text": "Per-Term Attribution (HAM ← 0 → SPAM)", "font": {"size": 14, "color": "#0F172A"}},
        xaxis_title="Linear Contribution (TF-IDF × Weight)",
        yaxis_title="",
        height=max(260, 28 * len(top) + 90),
        margin={"l": 16, "r": 48, "t": 44, "b": 42},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis={"gridcolor": "#E2E8F0", "zeroline": False},
    )
    return fig


def build_confusion_matrix_chart(cm: list[list[int]]) -> go.Figure:
    """Render an annotated confusion matrix heatmap."""
    labels = ["HAM", "SPAM"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Predicted {lbl}" for lbl in labels],
            y=[f"Actual {lbl}" for lbl in labels],
            colorscale=[[0, "#F0FDFA"], [1, "#0F766E"]],
            showscale=False,
            text=[[f"{val:,}" for val in row] for row in cm],
            texttemplate="%{text}",
            textfont={"size": 18},
            hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        height=310,
        margin={"l": 16, "r": 16, "t": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis={"autorange": "reversed"},
    )
    return fig


def build_curve_chart(
    x_vals: list[float],
    y_vals: list[float],
    title: str,
    x_title: str,
    y_title: str,
    color: str,
    diagonal: bool = False,
) -> go.Figure:
    """Render a clean ROC or Precision-Recall curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines",
            line={"color": color, "width": 2.6},
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.10)" if color == "#0F766E" else "rgba(217, 119, 6, 0.10)",
            name=title,
        )
    )
    if diagonal:
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line={"color": "#94A3B8", "dash": "dash", "width": 1.3},
                name="Random baseline",
                showlegend=False,
            )
        )
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": "#0F172A"}},
        xaxis_title=x_title,
        yaxis_title=y_title,
        xaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        yaxis={"range": [0, 1.02], "gridcolor": "#E2E8F0"},
        height=300,
        margin={"l": 16, "r": 16, "t": 44, "b": 38},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    return fig


def build_global_terms_chart(top_terms: dict[str, list[dict[str, Any]]], top_n: int = 15) -> go.Figure:
    """Plot the top global spam and ham features side-by-side."""
    spam_items = top_terms.get("spam", [])[:top_n]
    ham_items = top_terms.get("ham", [])[:top_n]
    combined = sorted(ham_items, key=lambda x: x["weight"]) + sorted(spam_items, key=lambda x: x["weight"])

    fig = go.Figure(
        go.Bar(
            x=[item["weight"] for item in combined],
            y=[item["term"] for item in combined],
            orientation="h",
            marker_color=["#DC2626" if item["weight"] > 0 else "#0F766E" for item in combined],
            hovertemplate="<b>%{y}</b><br>Model coefficient: %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#64748B")
    fig.update_layout(
        title={"text": f"Top {top_n} Global HAM vs. SPAM Model Terms", "font": {"size": 15, "color": "#0F172A"}},
        xaxis_title="Logistic Regression Coefficient",
        yaxis_title="",
        height=max(460, 20 * len(combined)),
        margin={"l": 16, "r": 24, "t": 44, "b": 38},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis={"gridcolor": "#E2E8F0"},
    )
    return fig
