"""Shared dark-theme UI primitives for the Streamlit application.

The module only contains presentation helpers (HTML/CSS fragments and Plotly
styling). It never imports or modifies the project's machine-learning modules.
"""

from __future__ import annotations

import html as html_lib

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Palette (matches .streamlit/config.toml)
# ---------------------------------------------------------------------------
BG = "#0B1020"
SIDEBAR_BG = "#111827"
CARD_BG = "#151E33"
PRIMARY = "#8B5CF6"
SECONDARY = "#22D3EE"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
BORDER = "#273449"

GREEN = "#34D399"
AMBER = "#FBBF24"
RED = "#F87171"
PINK = "#F472B6"
VIOLET = "#A78BFA"
SLATE = "#64748B"

PERFORMANCE_LEVELS = ["Low", "Average", "High"]
PERFORMANCE_COLORS = {
    "Low": RED,
    "Average": AMBER,
    "High": GREEN,
}

PLOTLY_FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
CHART_COLORWAY = [PRIMARY, SECONDARY, VIOLET, AMBER, GREEN, PINK, SLATE]


def _compact(fragment: str) -> str:
    """Flatten an HTML fragment so Markdown never treats indented lines as code."""
    return " ".join(
        line.strip() for line in fragment.strip().splitlines() if line.strip()
    )


def hex_to_rgba(color: str, alpha: float) -> str:
    """Convert a ``#RRGGBB`` colour to an ``rgba()`` string."""
    color = color.lstrip("#")
    if len(color) == 3:
        color = "".join(ch * 2 for ch in color)
    red, green, blue = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def performance_level(score: float) -> str:
    """Return the project's performance band for a final score."""
    if score < 60:
        return "Low"
    if score < 80:
        return "Average"
    return "High"


def performance_color(score: float) -> str:
    return PERFORMANCE_COLORS[performance_level(score)]


# ---------------------------------------------------------------------------
# Plotly styling
# ---------------------------------------------------------------------------
def style_figure(
    fig: go.Figure,
    *,
    title: str | None = None,
    height: int = 360,
    show_legend: bool = False,
    x_grid: bool = False,
    y_grid: bool = True,
) -> go.Figure:
    """Apply the dashboard's consistent dark Plotly theme in place."""
    if title:
        fig.update_layout(
            title=dict(
                text=title,
                x=0.012,
                xanchor="left",
                y=0.97,
                yanchor="top",
                font=dict(family=PLOTLY_FONT, size=15, color=TEXT),
            )
        )

    fig.update_layout(
        template=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOTLY_FONT, size=12.5, color=TEXT),
        height=height,
        margin=dict(
            l=16,
            r=16,
            t=58 if title else 20,
            b=16,
        ),
        colorway=CHART_COLORWAY,
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=PLOTLY_FONT, size=11, color=MUTED),
        ),
        hoverlabel=dict(
            bgcolor=CARD_BG,
            bordercolor=BORDER,
            font=dict(family=PLOTLY_FONT, size=12, color=TEXT),
        ),
        hovermode="closest",
        bargap=0.28,
        barcornerradius=6,
    )

    axis_common = dict(
        showline=True,
        linecolor=BORDER,
        linewidth=1,
        zeroline=False,
        ticks="",
        tickfont=dict(family=PLOTLY_FONT, size=11, color=MUTED),
        title_font=dict(family=PLOTLY_FONT, size=11.5, color=MUTED),
        automargin=True,
    )
    fig.update_xaxes(
        showgrid=x_grid,
        gridcolor=BORDER,
        gridwidth=0.6,
        griddash="dot",
        **axis_common,
    )
    fig.update_yaxes(
        showgrid=y_grid,
        gridcolor=BORDER,
        gridwidth=0.6,
        griddash="dot",
        **axis_common,
    )
    return fig


def render_chart(
    fig: go.Figure,
    *,
    caption: str | None = None,
    key: str | None = None,
) -> None:
    """Render a Plotly figure inside the global chart-card styling."""
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={
            "displayModeBar": False,
            "responsive": True,
            "displaylogo": False,
        },
        key=key,
    )
    if caption:
        st.markdown(
            _compact(
                f'<div class="chart-caption">{html_lib.escape(caption)}</div>'
            ),
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------------
def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    badges: list[str] | None = None,
) -> None:
    badges = badges or []
    badge_html = "".join(
        (
            f'<span class="badge"><span class="badge-dot" '
            f'style="background:{PRIMARY if i == 0 else SECONDARY}"></span>'
            f"{html_lib.escape(str(badge))}</span>"
        )
        for i, badge in enumerate(badges)
    )
    st.markdown(
        _compact(
            f"""
            <div class="page-header">
                <div class="page-eyebrow">{html_lib.escape(eyebrow)}</div>
                <h1 class="page-title">{html_lib.escape(title)}</h1>
                <p class="page-subtitle">{html_lib.escape(subtitle)}</p>
                <div class="badge-row">{badge_html}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_section(title: str, subtitle: str | None = None) -> None:
    subtitle_html = (
        f'<div class="section-sub">{html_lib.escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    st.markdown(
        _compact(
            f"""
            <div class="section-head">
                <div class="section-title">{html_lib.escape(title)}</div>
                {subtitle_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def kpi_card(
    icon: str,
    label: str,
    value: str,
    sub: str,
    accent: str = PRIMARY,
    badge: str | None = None,
) -> str:
    badge_html = (
        f'<span class="kpi-badge">{html_lib.escape(badge)}</span>' if badge else ""
    )
    return _compact(
        f"""
        <div class="kpi-card" style="--accent:{accent}; --accent-soft:{hex_to_rgba(accent, 0.13)}">
            <div class="kpi-head">
                <span class="kpi-icon">{html_lib.escape(icon)}</span>
                <span class="kpi-label">{html_lib.escape(label)}</span>
                {badge_html}
            </div>
            <div class="kpi-value">{html_lib.escape(value)}</div>
            <div class="kpi-sub">{html_lib.escape(sub)}</div>
        </div>
        """
    )


def render_kpi_grid(cards: list[str]) -> None:
    st.markdown(
        _compact('<div class="kpi-grid">' + "".join(cards) + "</div>"),
        unsafe_allow_html=True,
    )


def render_table_card(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    *,
    subtitle: str | None = None,
    highlight_index: int | None = None,
    caption: str | None = None,
) -> None:
    subtitle_html = (
        f'<div class="panel-sub">{html_lib.escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    head_html = "".join(f"<th>{html_lib.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for idx, row in enumerate(rows):
        row_class = "best-row" if highlight_index is not None and idx == highlight_index else ""
        cells = "".join(
            f"<td>{html_lib.escape(str(cell))}</td>" for cell in row
        )
        body_rows.append(f'<tr class="{row_class}">{cells}</tr>')
    caption_html = (
        f'<div class="panel-foot">{html_lib.escape(caption)}</div>'
        if caption
        else ""
    )
    st.markdown(
        _compact(
            f"""
            <div class="panel">
                <div class="panel-head">
                    <div class="panel-title">{html_lib.escape(title)}</div>
                    {subtitle_html}
                </div>
                <div class="table-wrap">
                    <table class="data-table">
                        <thead><tr>{head_html}</tr></thead>
                        <tbody>{''.join(body_rows)}</tbody>
                    </table>
                </div>
                {caption_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_result_card(
    score: float,
    band: str,
    model_name: str,
    mae: float,
) -> None:
    color = PERFORMANCE_COLORS.get(band, PRIMARY)
    low = max(0.0, score - mae)
    high = min(100.0, score + mae)
    meter = max(0.0, min(100.0, score))
    st.markdown(
        _compact(
            f"""
            <div class="result-card" style="--band:{color}; --band-soft:{hex_to_rgba(color, 0.14)}">
                <div class="result-top">
                    <span class="result-label">Predicted final score</span>
                    <span class="result-band">{html_lib.escape(band)} band</span>
                </div>
                <div class="result-value">{score:.1f}<span>/100</span></div>
                <div class="score-meter"><span style="width:{meter:.1f}%; background:{color}"></span></div>
                <div class="result-range">Indicative range <b>{low:.1f} – {high:.1f}</b> <span>(± test MAE)</span></div>
                <div class="result-meta">
                    <span>Model</span><b>{html_lib.escape(model_name)}</b>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_result_placeholder() -> None:
    st.markdown(
        _compact(
            """
            <div class="result-card result-placeholder">
                <div class="placeholder-icon">✨</div>
                <div class="placeholder-title">Ready to predict</div>
                <div class="placeholder-text">
                    Fill in the student profile and select
                    <b>Predict final score</b> to see the estimate here.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_class_legend() -> None:
    chips = "".join(
        (
            f'<span class="class-chip"><span class="class-dot" '
            f'style="background:{PERFORMANCE_COLORS[level]}"></span>{level}</span>'
        )
        for level in PERFORMANCE_LEVELS
    )
    st.markdown(
        _compact(f'<div class="class-legend">{chips}</div>'),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def format_int(value: float | int) -> str:
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return "—"


def format_pct(value: float, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def format_num(value: float, digits: int = 2) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"
