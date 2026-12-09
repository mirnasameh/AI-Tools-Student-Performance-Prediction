"""Classification page: evaluate performance-level prediction models."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model_service import CLASSIFICATION_MODELS, CLASS_LABELS, get_classification_bundle
from ui_theme import (
    AMBER,
    CARD_BG,
    GREEN,
    MUTED,
    PERFORMANCE_COLORS,
    PERFORMANCE_LEVELS,
    PRIMARY,
    SECONDARY,
    TEXT,
    VIOLET,
    kpi_card,
    render_chart,
    render_class_legend,
    render_kpi_grid,
    render_page_header,
    render_section,
    render_table_card,
    style_figure,
)


def _confusion_figure(confusion) -> go.Figure:
    text = [[f"{int(value):,}" for value in row] for row in confusion]
    fig = go.Figure(
        go.Heatmap(
            z=confusion,
            x=CLASS_LABELS,
            y=CLASS_LABELS,
            colorscale=[
                [0.0, "#151E33"],
                [0.35, "#4C1D95"],
                [1.0, PRIMARY],
            ],
            showscale=False,
            xgap=4,
            ygap=4,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=17, color=TEXT),
            hovertemplate=(
                "Actual: %{y}<br>Predicted: %{x}"
                "<br>Students: %{z:,}<extra></extra>"
            ),
        )
    )
    style_figure(
        fig,
        title="Confusion matrix",
        height=380,
        x_grid=False,
        y_grid=False,
    )
    fig.update_xaxes(title_text="Predicted", showgrid=False, side="bottom")
    fig.update_yaxes(title_text="Actual", autorange="reversed", showgrid=False)
    return fig


def _class_distribution_figure(y_test: pd.Series) -> go.Figure:
    counts = (
        pd.Series(y_test)
        .value_counts()
        .reindex(PERFORMANCE_LEVELS)
        .fillna(0)
        .astype(int)
    )
    total = int(counts.sum())
    fig = go.Figure(
        go.Pie(
            labels=counts.index.tolist(),
            values=counts.values,
            hole=0.62,
            sort=False,
            marker=dict(
                colors=[PERFORMANCE_COLORS[level] for level in PERFORMANCE_LEVELS],
                line=dict(color=CARD_BG, width=3),
            ),
            textinfo="value",
            textfont=dict(size=12, color=TEXT),
            hovertemplate=(
                "<b>%{label}</b><br>Students: %{value:,}"
                "<br>%{percent}<extra></extra>"
            ),
        )
    )
    style_figure(
        fig,
        title="Actual class distribution",
        height=380,
        show_legend=True,
    )
    fig.update_layout(
        annotations=[
            dict(
                text=(
                    f"<b>{total:,}</b>"
                    f"<br><span style='font-size:11px;color:{MUTED}'>test students</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20, color=TEXT),
            )
        ],
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            x=0.5,
            xanchor="center",
            font=dict(color=MUTED, size=11),
        ),
    )
    return fig


def _model_comparison_figure(metrics: dict) -> go.Figure:
    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    keys = ["accuracy", "precision", "recall", "f1"]
    colors = [PRIMARY, SECONDARY]

    fig = go.Figure()
    for color, (name, model_metrics) in zip(colors, metrics.items()):
        values = [model_metrics[key] * 100 for key in keys]
        fig.add_trace(
            go.Bar(
                name=name,
                x=metric_names,
                y=values,
                marker=dict(color=color, line=dict(width=0)),
                text=[f"{value:.1f}%" for value in values],
                textposition="outside",
                textfont=dict(color=TEXT, size=11),
                hovertemplate=(
                    f"<b>{name}</b><br>%{{x}}: %{{y:.1f}}%<extra></extra>"
                ),
            )
        )
    style_figure(
        fig,
        title="Metric comparison",
        height=380,
        show_legend=True,
    )
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="Score (%)", range=[0, 108])
    return fig


def render_classification_page() -> None:
    with st.spinner("Preparing classification models…"):
        bundle = get_classification_bundle()

    metrics: dict = bundle["metrics"]
    test_size = bundle["test_size"]

    render_page_header(
        "SUPERVISED CLASSIFICATION",
        "Performance Level Prediction",
        (
            "Evaluate how well the project's classification models separate students "
            "into Low, Average and High performance bands."
        ),
        badges=[
            f"{len(CLASSIFICATION_MODELS)} models",
            f"{len(CLASS_LABELS)} performance bands",
            f"{test_size:,} test students",
        ],
    )

    model_name = st.radio(
        "Classification model",
        CLASSIFICATION_MODELS,
        horizontal=True,
        help="Metrics are computed on the same held-out test split for both models.",
    )
    st.caption(
        "Precision, recall and F1 are weighted averages to account for the "
        "imbalanced Low / Average / High class distribution."
    )

    selected = metrics[model_name]
    render_kpi_grid(
        [
            kpi_card(
                "🎯",
                "Accuracy",
                f"{selected['accuracy'] * 100:.1f}%",
                "Correct predictions on the test split",
                PRIMARY,
            ),
            kpi_card(
                "🧩",
                "Precision",
                f"{selected['precision'] * 100:.1f}%",
                "Weighted average precision",
                SECONDARY,
            ),
            kpi_card(
                "📡",
                "Recall",
                f"{selected['recall'] * 100:.1f}%",
                "Weighted average recall",
                AMBER,
            ),
            kpi_card(
                "⚖️",
                "F1-score",
                f"{selected['f1'] * 100:.1f}%",
                "Weighted harmonic mean",
                GREEN,
            ),
        ]
    )

    render_section(
        "Confusion matrix & class balance",
        f"Prediction behaviour for {model_name} on the {test_size:,}-student test split.",
    )
    render_class_legend()

    matrix_col, distribution_col = st.columns([1.15, 1], gap="large")
    with matrix_col:
        render_chart(
            _confusion_figure(selected["confusion"]),
            caption=(
                "Rows show the actual class and columns show the predicted class. "
                "Diagonal cells are correct predictions; purple intensity tracks volume."
            ),
        )
    with distribution_col:
        render_chart(
            _class_distribution_figure(bundle["y_test"]),
            caption=(
                "Low performers dominate the test split, which is why weighted "
                "precision, recall and F1 are reported above."
            ),
        )

    # Model comparison ------------------------------------------------------
    render_section(
        "Model comparison",
        "Compare both classifiers across the same accuracy, precision, recall and F1 metrics.",
    )

    best_name = max(metrics, key=lambda name: metrics[name]["f1"])
    best_index = list(metrics.keys()).index(best_name)
    comparison_rows = [
        [
            name,
            f"{metrics[name]['accuracy'] * 100:.1f}%",
            f"{metrics[name]['precision'] * 100:.1f}%",
            f"{metrics[name]['recall'] * 100:.1f}%",
            f"{metrics[name]['f1'] * 100:.1f}%",
            "★ Best F1" if name == best_name else "—",
        ]
        for name in metrics
    ]

    table_col, chart_col = st.columns([1.05, 1], gap="large")
    with table_col:
        render_table_card(
            "Classification model comparison",
            ["Model", "Accuracy", "Precision", "Recall", "F1", "Status"],
            comparison_rows,
            subtitle="Weighted metrics on the held-out test split",
            highlight_index=best_index,
            caption=(
                f"{best_name} has the strongest test F1-score. Metrics are computed "
                "live with the same definitions used by the project."
            ),
        )
    with chart_col:
        render_chart(
            _model_comparison_figure(metrics),
            caption=(
                "Grouped comparison of the four headline metrics. Higher is better "
                "for every metric shown."
            ),
        )

    with st.expander("Classification notes & methodology"):
        st.markdown(
            f"""
            - **Models:** the project's Logistic Regression and KNN
              classification pipelines are reused with in-pipeline feature
              selection and CV-tuned hyperparameters.
            - **Target:** Low = `final_score` < 60, Average = 60 to < 80,
              High = `final_score` ≥ 80. The dataset's legacy
              `performance_category` column is not used.
            - **Data split:** 80/20 stratified train–test split
              ({bundle['train_size']:,} train / {test_size:,} test), using the
              project's existing preparation function.
            - **Tuning:** the selected features, regularisation strength and KNN
              neighbourhood size were chosen by 5-fold cross-validation on the
              training split only; the test split is used only for final reporting.
            - **Metrics:** accuracy plus weighted precision, recall and F1,
              computed in memory on the test predictions.
            - **Confusion matrix:** rows are actual classes and columns are
              predicted classes, in the order Low, Average, High.
            """
        )

    st.caption(
        "Classification · Metrics use the project's existing models and test split."
    )
