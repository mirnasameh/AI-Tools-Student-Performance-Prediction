"""Dashboard / Home page for the Student Performance Streamlit app."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_data import (
    compute_kpis,
    performance_counts,
)
from ui_theme import (
    AMBER,
    CARD_BG,
    GREEN,
    MUTED,
    PERFORMANCE_COLORS,
    PERFORMANCE_LEVELS,
    PINK,
    PRIMARY,
    SECONDARY,
    TEXT,
    VIOLET,
    format_int,
    format_pct,
    kpi_card,
    render_chart_card,
    render_kpi_grid,
    render_page_footer,
    render_page_header,
    render_section,
    style_figure,
)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _performance_figure(counts: pd.Series, shares: pd.Series) -> go.Figure:
    values = counts.values
    fig = go.Figure(
        go.Bar(
            x=PERFORMANCE_LEVELS,
            y=values,
            marker=dict(
                color=[PERFORMANCE_COLORS[level] for level in PERFORMANCE_LEVELS],
                line=dict(width=0),
            ),
            text=[f"{value:,}" for value in values],
            textposition="outside",
            textfont=dict(color=TEXT, size=12),
            customdata=shares.round(1).values,
            hovertemplate=(
                "<b>%{x}</b><br>Students: %{y:,}"
                "<br>Share of dataset: %{customdata:.1f}%<extra></extra>"
            ),
            width=0.52,
        )
    )
    style_figure(fig, height=320)
    top = int(values.max()) if len(values) else 1
    fig.update_yaxes(title_text="Students", range=[0, top * 1.18])
    fig.update_xaxes(title_text="")
    return fig


def _score_histogram(df: pd.DataFrame) -> go.Figure:
    scores = df["final_score"].dropna()
    mean_score = float(scores.mean()) if len(scores) else float("nan")

    fig = go.Figure(
        go.Histogram(
            x=scores,
            nbinsx=40,
            marker=dict(color=PRIMARY, opacity=0.92, line=dict(width=0)),
            hovertemplate="Score: %{x}<br>Students: %{y}<extra></extra>",
        )
    )
    for threshold, color in ((60, AMBER), (80, GREEN)):
        fig.add_vline(x=threshold, line_width=1.4, line_dash="dash", line_color=color)
        fig.add_annotation(
            x=threshold,
            y=1.0,
            yref="paper",
            text=str(threshold),
            showarrow=False,
            font=dict(size=11, color=color),
            yshift=10,
        )
    if not np.isnan(mean_score):
        fig.add_vline(
            x=mean_score, line_width=1.4, line_dash="dot", line_color=SECONDARY
        )
        fig.add_annotation(
            x=mean_score,
            y=1.0,
            yref="paper",
            text=f"Mean {mean_score:.1f}",
            showarrow=False,
            font=dict(size=11, color=SECONDARY),
            yshift=10,
        )

    style_figure(fig, height=320)
    fig.update_xaxes(title_text="Final score")
    fig.update_yaxes(title_text="Students")
    return fig


def _ai_adoption_figure(df: pd.DataFrame, adoption_rate: float) -> go.Figure:
    order = ["Uses AI", "Does not use AI"]
    counts = df["ai_adopter"].value_counts().reindex(order).fillna(0).astype(int)

    fig = go.Figure(
        go.Pie(
            labels=counts.index.tolist(),
            values=counts.values,
            hole=0.66,
            sort=False,
            marker=dict(
                colors=[PRIMARY, "#1A2338"],
                line=dict(color=CARD_BG, width=3),
            ),
            textinfo="percent",
            textfont=dict(size=12, color=TEXT),
            hovertemplate=(
                "<b>%{label}</b><br>Students: %{value:,}<br>"
                "%{percent}<extra></extra>"
            ),
        )
    )
    style_figure(fig, height=315, show_legend=True)
    fig.update_layout(
        annotations=[
            dict(
                text=(
                    f"<b>{adoption_rate:.1f}%</b>"
                    f"<br><span style='font-size:11px;color:{MUTED}'>use AI</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=22, color=TEXT),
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


def _ai_tools_figure(df: pd.DataFrame) -> go.Figure:
    counts = df["ai_tools_used"].value_counts().sort_values()
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker=dict(color=SECONDARY, line=dict(width=0)),
            text=[f"{value:,}" for value in counts.values],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            hovertemplate="<b>%{y}</b><br>Students: %{x:,}<extra></extra>",
        )
    )
    style_figure(
        fig,
        height=315,
        x_grid=True,
        y_grid=False,
    )
    top = int(counts.max()) if len(counts) else 1
    fig.update_xaxes(title_text="Students", range=[0, top * 1.2])
    fig.update_yaxes(title_text="")
    return fig


def _ai_purpose_figure(df: pd.DataFrame) -> go.Figure:
    counts = df["ai_usage_purpose"].value_counts().sort_values()
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker=dict(color=VIOLET, line=dict(width=0)),
            text=[f"{value:,}" for value in counts.values],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            hovertemplate="<b>%{y}</b><br>Students: %{x:,}<extra></extra>",
        )
    )
    style_figure(
        fig,
        height=320,
        x_grid=True,
        y_grid=False,
    )
    top = int(counts.max()) if len(counts) else 1
    fig.update_xaxes(title_text="Students", range=[0, top * 1.2])
    fig.update_yaxes(title_text="")
    return fig


def _score_by_adoption_figure(df: pd.DataFrame) -> go.Figure:
    order = ["Uses AI", "Does not use AI"]
    plot_df = df[df["ai_adopter"].isin(order) & df["final_score"].notna()]
    fig = px.box(
        plot_df,
        x="ai_adopter",
        y="final_score",
        color="ai_adopter",
        color_discrete_map={"Uses AI": PRIMARY, "Does not use AI": "#64748B"},
        category_orders={"ai_adopter": order},
        points=False,
    )
    fig.update_traces(boxmean=True, line=dict(width=1.6))
    style_figure(fig, height=320)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="Final score", range=[0, 100])
    return fig


def _score_by_purpose_figure(df: pd.DataFrame) -> go.Figure:
    grouped = (
        df.dropna(subset=["final_score"])
        .groupby("ai_usage_purpose")["final_score"]
        .agg(["mean", "count"])
        .sort_values("mean")
    )
    fig = go.Figure(
        go.Bar(
            x=grouped["mean"],
            y=grouped.index,
            orientation="h",
            marker=dict(color=PINK, line=dict(width=0)),
            text=[f"{value:.1f}" for value in grouped["mean"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            customdata=grouped["count"],
            hovertemplate=(
                "<b>%{y}</b><br>Average score: %{x:.1f}"
                "<br>Students: %{customdata:,}<extra></extra>"
            ),
        )
    )
    style_figure(
        fig,
        height=320,
        x_grid=True,
        y_grid=False,
    )
    fig.update_xaxes(title_text="Average final score", range=[0, 110])
    fig.update_yaxes(title_text="")
    return fig


def _grade_performance_figure(df: pd.DataFrame) -> go.Figure:
    preferred = ["10th", "11th", "12th", "1st Year", "2nd Year", "3rd Year"]
    present = list(df["grade_level"].dropna().unique())
    grade_order = [grade for grade in preferred if grade in present]
    grade_order += [grade for grade in present if grade not in grade_order]

    pivot = pd.crosstab(df["grade_level"], df["performance_level"])
    pivot = pivot.reindex(index=grade_order, columns=PERFORMANCE_LEVELS).fillna(0)

    fig = go.Figure()
    for level in PERFORMANCE_LEVELS:
        fig.add_trace(
            go.Bar(
                name=level,
                x=pivot.index,
                y=pivot[level],
                marker=dict(
                    color=PERFORMANCE_COLORS[level],
                    line=dict(width=0),
                ),
                hovertemplate=(
                    f"Grade: %{{x}}<br>{level}: %{{y:,}}<extra></extra>"
                ),
            )
        )
    style_figure(
        fig,
        height=320,
        show_legend=True,
    )
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="Students")
    return fig


# ---------------------------------------------------------------------------
# Page renderer
# ---------------------------------------------------------------------------
def render_dashboard(df: pd.DataFrame, kpis: dict[str, float] | None = None) -> None:
    kpis = kpis or compute_kpis(df)

    render_page_header(
        "ACADEMIC ANALYTICS",
        "Student Performance Analytics",
        (
            "Monitor academic outcomes, AI adoption and the signals that shape "
            "student performance across the full dataset."
        ),
        badges=[
            f"{kpis['total_students']:,} students",
            f"{kpis['adoption_rate']:.1f}% AI adoption",
            f"{kpis['pass_rate']:.1f}% pass rate",
        ],
    )

    # KPI cards -------------------------------------------------------------
    render_kpi_grid(
        [
            kpi_card(
                "students",
                "Total students",
                format_int(kpis["total_students"]),
                "Records in the cleaned dataset",
                PRIMARY,
            ),
            kpi_card(
                "ai",
                "AI adoption rate",
                format_pct(kpis["adoption_rate"]),
                f"{kpis['ai_adopters']:,} of {kpis['ai_students']:,} students use AI",
                SECONDARY,
            ),
            kpi_card(
                "score",
                "Average final score",
                f"{kpis['average_score']:.1f}",
                f"out of 100 · median {kpis['median_score']:.1f}",
                VIOLET,
            ),
            kpi_card(
                "check",
                "Pass rate",
                format_pct(kpis["pass_rate"]),
                "final_score ≥ 60 · project pass threshold",
                GREEN,
                badge="Target-based",
            ),
            kpi_card(
                "award",
                "High performers",
                format_pct(kpis["high_share"]),
                f"{kpis['high_count']:,} students scored 80 or above",
                AMBER,
            ),
        ]
    )

    # Pre-compute live metrics for sections ---------------------------------
    counts = performance_counts(df)
    shares = counts / max(int(counts.sum()), 1) * 100
    scores = df["final_score"].dropna()
    mean_score = float(scores.mean()) if len(scores) else float("nan")
    median_score = float(scores.median()) if len(scores) else float("nan")

    tool_counts = df["ai_tools_used"].value_counts()
    purpose_counts = df["ai_usage_purpose"].value_counts()
    top_tool = tool_counts.index[0] if len(tool_counts) else "n/a"
    top_tool_count = int(tool_counts.iloc[0]) if len(tool_counts) else 0
    top_purpose = purpose_counts.index[0] if len(purpose_counts) else "n/a"
    top_purpose_count = int(purpose_counts.iloc[0]) if len(purpose_counts) else 0
    non_adopters = kpis["ai_students"] - kpis["ai_adopters"]

    adoption_means = (
        df[df["ai_adopter"].isin(["Uses AI", "Does not use AI"])]
        .groupby("ai_adopter")["final_score"]
        .mean()
    )
    mean_ai = float(adoption_means.get("Uses AI", np.nan))
    mean_non = float(adoption_means.get("Does not use AI", np.nan))
    mean_diff = abs(mean_ai - mean_non)

    purpose_means = (
        df.dropna(subset=["final_score"])
        .groupby("ai_usage_purpose")["final_score"]
        .mean()
    )
    purpose_min = float(purpose_means.min()) if len(purpose_means) else float("nan")
    purpose_max = float(purpose_means.max()) if len(purpose_means) else float("nan")

    grade_means = (
        df.dropna(subset=["final_score"]).groupby("grade_level")["final_score"].mean()
    )
    grade_min = float(grade_means.min()) if len(grade_means) else float("nan")
    grade_max = float(grade_means.max()) if len(grade_means) else float("nan")

    section_filter = (
        st.segmented_control(
            "Dashboard section view",
            ["All Views", "Performance", "AI Usage", "Deeper Insights"],
            default="All Views",
            selection_mode="single",
            required=True,
            label_visibility="collapsed",
            key="dashboard_section_filter",
        )
        or "All Views"
    )

    # Performance overview --------------------------------------------------
    if section_filter in ("All Views", "Performance"):
        render_section(
            "Performance overview",
            "How final scores are distributed across the project's fixed performance bands.",
        )
        left, right = st.columns(2, gap="medium")
        with left:
            render_chart_card(
                _performance_figure(counts, shares),
                title="Student performance distribution",
                tag="Bands",
                caption=(
                    f"Low: {shares['Low']:.1f}% · Average: {shares['Average']:.1f}% · "
                    f"High: {shares['High']:.1f}%. Bands use the project thresholds: "
                    "Low < 60, Average 60 to <80, High ≥ 80."
                ),
                key="dash_perf",
                accent=PRIMARY,
            )
        with right:
            render_chart_card(
                _score_histogram(df),
                title="Final score distribution",
                tag="Histogram",
                caption=(
                    f"Mean score is {mean_score:.1f} and median is {median_score:.1f}. "
                    "Dashed lines mark the 60 and 80 band boundaries; the dotted line marks the mean."
                ),
                key="dash_hist",
                accent=SECONDARY,
            )

    # AI adoption and usage -------------------------------------------------
    if section_filter in ("All Views", "AI Usage"):
        render_section(
            "AI usage & outcomes",
            "Who uses AI, which tools they choose, and how usage patterns relate to scores.",
        )
        ai_col1, ai_col2 = st.columns(2, gap="medium")
        with ai_col1:
            render_chart_card(
                _ai_adoption_figure(df, kpis["adoption_rate"]),
                title="AI adoption",
                tag="Share",
                caption=(
                    f"{kpis['ai_adopters']:,} students use AI ({kpis['adoption_rate']:.1f}%), "
                    f"while {non_adopters:,} do not. Adoption is derived from the `uses_ai` column."
                ),
                key="dash_adopt",
                accent=PRIMARY,
            )
        with ai_col2:
            render_chart_card(
                _ai_tools_figure(df),
                title="AI tools used",
                tag="Tools",
                caption=(
                    f"{top_tool} is the most common choice ({top_tool_count:,} students). "
                    "Counts reflect the actual `ai_tools_used` values reported in the dataset."
                ),
                key="dash_tools",
                accent=SECONDARY,
            )

        rel_col1, rel_col2 = st.columns(2, gap="medium")
        with rel_col1:
            render_chart_card(
                _ai_purpose_figure(df),
                title="AI usage purpose",
                tag="Intent",
                caption=(
                    f"{top_purpose} is the most common purpose ({top_purpose_count:,} students). "
                    "Based on the actual `ai_usage_purpose` categories."
                ),
                key="dash_purpose",
                accent=VIOLET,
            )
        with rel_col2:
            render_chart_card(
                _score_by_adoption_figure(df),
                title="Final score by AI adoption",
                tag="Distribution",
                caption=(
                    f"Average final score is {mean_ai:.1f} for AI users and {mean_non:.1f} for "
                    f"non-users (a difference of {mean_diff:.1f} points). The distributions overlap "
                    "almost completely, so adoption alone does not explain performance here."
                ),
                key="dash_score_adopt",
                accent=PRIMARY,
            )

    # Additional insights ---------------------------------------------------
    if section_filter in ("All Views", "Deeper Insights"):
        render_section(
            "Deeper insights",
            "How final scores vary across AI usage purposes and grade levels.",
        )
        insight_col1, insight_col2 = st.columns(2, gap="medium")
        with insight_col1:
            render_chart_card(
                _score_by_purpose_figure(df),
                title="Average final score by AI usage purpose",
                tag="Comparison",
                caption=(
                    f"Average scores range from {purpose_min:.1f} to {purpose_max:.1f} across usage "
                    "purposes. The spread is small, so purpose alone is not a strong differentiator."
                ),
                key="dash_score_purpose",
                accent=PINK,
            )
        with insight_col2:
            render_chart_card(
                _grade_performance_figure(df),
                title="Performance mix by grade level",
                tag="Cohorts",
                caption=(
                    f"Average final score by grade ranges from {grade_min:.1f} to {grade_max:.1f}. "
                    "High performers stay rare in every grade, and the Low band dominates throughout."
                ),
                key="dash_grade_mix",
                accent=GREEN,
            )

    # Data notes ------------------------------------------------------------
    with st.expander("Data notes & methodology"):
        st.markdown(
            f"""
            - **Source:** `data/cleaned_dataset.xlsx` — {kpis['total_students']:,} rows and
              {df.shape[1] - 2:,} original columns (plus derived `performance_level` and `ai_adopter`).
            - **Classification bands:** Low = `final_score` < 60, Average = 60 to < 80,
              High = `final_score` ≥ 80. The existing `performance_category` column uses a different
              `Low/Medium/High` scheme and is **not** used here.
            - **Pass rate:** computed as `final_score` ≥ 60, the same boundary that separates the
              Low band. The dataset's `passed` column is deliberately **not** used because it marks
              {int(df['passed'].sum()):,} students ({df['passed'].mean() * 100:.1f}%) as passed while
              many of them have a final score below 60.
            - **AI adoption:** defined as `uses_ai == 1`; adoption rate is computed only over students
              with a recorded `uses_ai` value.
            - **Data quality note:** `accuracy_rating`, `satisfaction_score` and
              `time_saved_hours_per_week` come from a 288-row side file merged onto 8,000 students and
              are therefore mostly imputed. They are intentionally **not** used in these charts.
            - **Statistics** are computed live from the dataset at load time — no values are hard-coded.
            """
        )

    render_page_footer(
        "Dashboard · Live analytics workspace · Data loaded from data/cleaned_dataset.xlsx"
    )
