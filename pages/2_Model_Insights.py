"""Model Insights: Evaluation metrics, ROC/PR curves, threshold trade-offs, and global terms."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from msgshield.predictor import load_metrics  # noqa: E402
from msgshield.ui import (  # noqa: E402
    build_confusion_matrix_chart,
    build_curve_chart,
    build_global_terms_chart,
    inject_styles,
    render_hero,
)


def main() -> None:
    st.set_page_config(
        page_title="Model Insights — MsgShield",
        page_icon="📊",
        layout="wide",
    )
    inject_styles()
    render_hero(
        "📊 Model Insights & Performance",
        "Held-out evaluation metrics, diagnostic curves, threshold trade-offs, and global feature weights.",
    )

    try:
        metrics = load_metrics()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python scripts/train.py` to generate evaluation artifacts.")
        st.stop()

    scores = metrics["scores"]
    ds = metrics["dataset"]

    st.caption(
        f"Model: **{metrics['model_name']}** • Trained: `{metrics['trained_at_utc']}` • "
        f"Train/Test split: **{metrics['train_size']:,} / {metrics['test_size']:,}** • "
        f"Vocabulary: **{metrics['vocabulary_size']:,}** n-grams"
    )

    # KPI metrics
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Accuracy", f"{scores['accuracy'] * 100:.2f}%")
    k2.metric("Precision", f"{scores['precision'] * 100:.2f}%")
    k3.metric("Recall", f"{scores['recall'] * 100:.2f}%")
    k4.metric("F1 Score", f"{scores['f1'] * 100:.2f}%")
    k5.metric("ROC-AUC", f"{scores['roc_auc']:.4f}")
    k6.metric("PR-AUC", f"{scores['pr_auc']:.4f}")

    st.divider()

    # Confusion matrix & dataset class balance
    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown(f"#### Confusion Matrix (@ {metrics['default_threshold']:.2f} threshold)")
        st.plotly_chart(build_confusion_matrix_chart(metrics["confusion_matrix"]), width="stretch")

    with c2:
        st.markdown("#### Dataset Composition")
        bar_fig = go.Figure(
            go.Bar(
                x=["HAM (Legitimate)", "SPAM"],
                y=[ds["ham_count"], ds["spam_count"]],
                marker_color=["#0F766E", "#DC2626"],
                text=[f"{ds['ham_count']:,}", f"{ds['spam_count']:,}"],
                textposition="outside",
            )
        )
        bar_fig.update_layout(
            height=240,
            margin={"l": 16, "r": 16, "t": 16, "b": 24},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            yaxis={"gridcolor": "#E2E8F0"},
        )
        st.plotly_chart(bar_fig, width="stretch")
        st.caption(
            f"Total messages: **{ds['total_messages']:,}** ({ds['spam_ratio'] * 100:.1f}% spam) • "
            f"Exact duplicate rows in raw corpus: **{ds['duplicate_rows']:,}** • "
            f"Avg chars — HAM: **{ds['avg_char_count'].get('ham', 0)}**, SPAM: **{ds['avg_char_count'].get('spam', 0)}**"
        )

    # ROC & PR Curves
    r1, r2 = st.columns(2)
    with r1:
        st.plotly_chart(
            build_curve_chart(
                metrics["roc_curve"]["fpr"],
                metrics["roc_curve"]["tpr"],
                title=f"ROC Curve (AUC = {scores['roc_auc']:.4f})",
                x_title="False Positive Rate",
                y_title="True Positive Rate",
                color="#0F766E",
                diagonal=True,
            ),
            width="stretch",
        )
    with r2:
        st.plotly_chart(
            build_curve_chart(
                metrics["pr_curve"]["recall"],
                metrics["pr_curve"]["precision"],
                title=f"Precision–Recall Curve (AP = {scores['pr_auc']:.4f})",
                x_title="Recall",
                y_title="Precision",
                color="#D97706",
            ),
            width="stretch",
        )

    # Threshold trade-off chart
    st.markdown("#### Decision Threshold Trade-Off")
    sweep_df = pd.DataFrame(metrics["threshold_sweep"])
    sweep_fig = go.Figure()
    for col, color, name in [
        ("precision", "#0F766E", "Precision"),
        ("recall", "#DC2626", "Recall"),
        ("f1", "#1D4ED8", "F1 Score"),
    ]:
        sweep_fig.add_trace(
            go.Scatter(
                x=sweep_df["threshold"],
                y=sweep_df[col],
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2.4},
            )
        )
    sweep_fig.add_vline(
        x=metrics["default_threshold"],
        line_dash="dash",
        line_color="#475569",
        annotation_text="Default",
    )
    sweep_fig.update_layout(
        xaxis_title="Decision Threshold",
        yaxis_title="Score",
        yaxis={"range": [0.4, 1.02], "gridcolor": "#E2E8F0"},
        xaxis={"gridcolor": "#E2E8F0"},
        height=320,
        margin={"l": 16, "r": 16, "t": 20, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(sweep_fig, width="stretch")

    # Global top terms
    st.markdown("#### Global Feature Weights")
    st.caption("Learned Logistic Regression coefficients across the entire SMS vocabulary.")
    st.plotly_chart(
        build_global_terms_chart(metrics["global_top_terms"], top_n=15),
        width="stretch",
    )


if __name__ == "__main__":
    main()
