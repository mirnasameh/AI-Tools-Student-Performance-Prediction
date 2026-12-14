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
BG = "#04060D"
SIDEBAR_BG = "#070A12"
CARD_BG = "#0B101D"
CARD_ELEVATED = "#10172A"
PRIMARY = "#8B5CF6"
PRIMARY_BRIGHT = "#A78BFA"
SECONDARY = "#22D3EE"
TEXT = "#F8FAFC"
MUTED = "#8A98B1"
BORDER = "#161F33"

GREEN = "#34D399"
AMBER = "#FBBF24"
RED = "#F87171"
PINK = "#F472B6"
VIOLET = "#A78BFA"
SLATE = "#64748B"

PERFORMANCE_LEVELS = ["Low", "Medium", "High"]
PERFORMANCE_COLORS = {
    "Low": RED,
    "Medium": AMBER,
    "High": GREEN,
}
PERFORMANCE_BAND_RANGES = {
    "Low": "final_score ≤ 50",
    "Medium": "50 < final_score ≤ 75",
    "High": "final_score > 75",
}

PLOTLY_FONT = "'Plus Jakarta Sans', 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"
CHART_COLORWAY = [PRIMARY, SECONDARY, VIOLET, AMBER, GREEN, PINK, SLATE]

_SVG_ICONS: dict[str, str] = {
    "students": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 10v6M2 10l10-5 10 5-10 5z"/>'
        '<path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>'
    ),
    "ai": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l1.9 4.6L18.5 9.5l-4.6 1.9L12 16l-1.9-4.6L5.5 9.5l4.6-1.9z"/>'
        '<path d="M5 19l1-2.5L8.5 15.5 6 14.5 5 12l-1 2.5L1.5 15.5 4 16.5z"/>'
        '<path d="M19 19l.7-1.7L21.5 16.5l-1.8-.8L19 14l-.7 1.7-1.8.8 1.8.8z"/></svg>'
    ),
    "score": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
        '<polyline points="16 7 22 7 22 13"/></svg>'
    ),
    "check": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
        '<polyline points="22 4 12 14.01 9 11.01"/></svg>'
    ),
    "award": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="8" r="6"/>'
        '<path d="M15.477 12.89L17 22l-5-3-5 3 1.523-9.11"/></svg>'
    ),
    "mae": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3v18h18"/>'
        '<path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"/></svg>'
    ),
    "mse": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<path d="M3 9h18M9 21V9"/></svg>'
    ),
    "target": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/>'
        '<circle cx="12" cy="12" r="6"/>'
        '<circle cx="12" cy="12" r="2"/></svg>'
    ),
    "spark": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>'
    ),
}


def _compact(fragment: str) -> str:
    """Flatten an HTML fragment so Markdown never treats indented lines as code."""
    return " ".join(
        line.strip() for line in fragment.strip().splitlines() if line.strip()
    )


def _icon_markup(icon: str) -> str:
    """Return crisp inline SVG if ``icon`` is a known key, else escaped text."""
    svg = _SVG_ICONS.get(icon)
    if svg:
        return svg
    return html_lib.escape(icon)


def hex_to_rgba(color: str, alpha: float) -> str:
    """Convert a ``#RRGGBB`` colour to an ``rgba()`` string."""
    color = color.lstrip("#")
    if len(color) == 3:
        color = "".join(ch * 2 for ch in color)
    red, green, blue = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def performance_level(score: float) -> str:
    """Return the project's performance category for a final score."""
    if score <= 50:
        return "Low"
    if score <= 75:
        return "Medium"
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
    height: int = 340,
    show_legend: bool = False,
    x_grid: bool = False,
    y_grid: bool = True,
) -> go.Figure:
    """Apply the dashboard's consistent dark Plotly theme in place."""
    if title:
        fig.update_layout(
            title=dict(
                text=title,
                x=0.01,
                xanchor="left",
                y=0.96,
                yanchor="top",
                font=dict(family=PLOTLY_FONT, size=14, color=TEXT, weight=700),
            )
        )

    fig.update_layout(
        template=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOTLY_FONT, size=12, color=TEXT),
        height=height,
        margin=dict(
            l=12,
            r=14,
            t=46 if title else 16,
            b=14,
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
            bgcolor="#050811",
            bordercolor="#26334D",
            font=dict(family=PLOTLY_FONT, size=12, color=TEXT),
        ),
        hovermode="closest",
        bargap=0.30,
        barcornerradius=7,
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
        gridcolor="rgba(148, 163, 184, 0.06)",
        gridwidth=0.7,
        griddash="dot",
        **axis_common,
    )
    fig.update_yaxes(
        showgrid=y_grid,
        gridcolor="rgba(148, 163, 184, 0.06)",
        gridwidth=0.7,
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
    """Render a Plotly figure cleanly."""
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


def render_chart_card(
    fig: go.Figure,
    *,
    title: str,
    tag: str,
    caption: str | None = None,
    key: str,
    accent: str = PRIMARY,
) -> None:
    """Render a unified Bento chart card containing header, plot, and caption."""
    with st.container(border=True, key=f"bento_{key}"):
        st.markdown(
            _compact(
                f"""
                <div class="bento-card-head">
                    <span class="bento-card-title">{html_lib.escape(title)}</span>
                    <span class="bento-card-tag" style="--tag-color:{accent}; --tag-bg:{hex_to_rgba(accent, 0.14)}">
                        {html_lib.escape(tag)}
                    </span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config={
                "displayModeBar": False,
                "responsive": True,
                "displaylogo": False,
            },
            key=f"plot_{key}",
        )
        if caption:
            st.markdown(
                _compact(
                    f'<div class="bento-card-foot">{html_lib.escape(caption)}</div>'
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
            f'style="background:{PRIMARY_BRIGHT if i % 2 == 0 else SECONDARY}"></span>'
            f"{html_lib.escape(str(badge))}</span>"
        )
        for i, badge in enumerate(badges)
    )
    st.markdown(
        _compact(
            f"""
            <div class="page-header">
                <div class="page-header-top">
                    <span class="page-eyebrow">{html_lib.escape(eyebrow)}</span>
                    <span class="live-pill"><span class="live-dot"></span>Live Model Engine</span>
                </div>
                <h1 class="page-title">{html_lib.escape(title.strip())}</h1>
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
                <div class="section-title-row">
                    <span class="section-accent"></span>
                    <div class="section-title">{html_lib.escape(title)}</div>
                </div>
                {subtitle_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_insight_strip(items: list[tuple[str, str, str, str]]) -> None:
    """Render a 3-column executive highlight strip: (label, value, detail, accent)."""
    cards = []
    for label, value, detail, accent in items:
        cards.append(
            f"""
            <div class="insight-pill-card" style="--accent:{accent}; --accent-soft:{hex_to_rgba(accent, 0.13)}">
                <div class="insight-pill-top">
                    <span class="insight-pill-dot"></span>
                    <span class="insight-pill-label">{html_lib.escape(label)}</span>
                </div>
                <div class="insight-pill-value">{html_lib.escape(value)}</div>
                <div class="insight-pill-detail">{html_lib.escape(detail)}</div>
            </div>
            """
        )
    st.markdown(
        _compact(f'<div class="insight-strip">{"".join(cards)}</div>'),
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
        <div class="kpi-card" style="--accent:{accent}; --accent-soft:{hex_to_rgba(accent, 0.15)}">
            <div class="kpi-head">
                <span class="kpi-icon" style="color:{accent}">{_icon_markup(icon)}</span>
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
        row_class = (
            "best-row"
            if highlight_index is not None and idx == highlight_index
            else ""
        )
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
            <div class="result-card" style="--band:{color}; --band-soft:{hex_to_rgba(color, 0.15)}">
                <div class="result-top">
                    <span class="result-label">Predicted final score</span>
                    <span class="result-band">{html_lib.escape(band)} band</span>
                </div>
                <div class="result-value">{score:.1f}<span>/100</span></div>
                <div class="score-meter-wrap">
                    <div class="score-meter"><span style="width:{meter:.1f}%; background:{color}"></span></div>
                    <div class="score-scale">
                        <span>0</span>
                        <span style="left:50%">50</span>
                        <span style="left:75%">75</span>
                        <span style="left:100%">100</span>
                    </div>
                </div>
                <div class="result-range">Indicative range <b>{low:.1f} – {high:.1f}</b> <span>(± test MAE)</span></div>
                <div class="result-meta">
                    <span>Active Model</span><b>{html_lib.escape(model_name)}</b>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_result_placeholder() -> None:
    st.markdown(
        _compact(
            f"""
            <div class="result-card result-placeholder">
                <div class="placeholder-icon-wrap">{_icon_markup("spark")}</div>
                <div class="placeholder-title">Ready to predict</div>
                <div class="placeholder-text">
                    Adjust any features across the studio tabs on the left and click
                    <b>Predict Final Score</b> to generate a live estimate.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_classification_result_card(
    band: str,
    probabilities: dict[str, float] | None,
    model_name: str,
) -> None:
    color = PERFORMANCE_COLORS.get(band, PRIMARY)
    band_range = PERFORMANCE_BAND_RANGES.get(band, "")
    confidence = (
        probabilities.get(band, 0.0) * 100.0 if probabilities else None
    )
    confidence_html = (
        f'<div class="result-range">Model confidence <b>{confidence:.1f}%</b> '
        f'<span>({html_lib.escape(band_range)})</span></div>'
        if confidence is not None
        else f'<div class="result-range">Score band <b>{html_lib.escape(band_range)}</b></div>'
    )

    prob_rows = ""
    if probabilities:
        items = []
        for level in PERFORMANCE_LEVELS:
            pct = max(
                0.0,
                min(100.0, float(probabilities.get(level, 0.0)) * 100.0),
            )
            level_color = PERFORMANCE_COLORS.get(level, PRIMARY)
            items.append(
                f"""
                <div class="prob-row">
                    <div class="prob-head">
                        <span class="prob-name">
                            <span class="prob-dot" style="background:{level_color}"></span>
                            {html_lib.escape(level)}
                        </span>
                        <b>{pct:.1f}%</b>
                    </div>
                    <div class="score-meter">
                        <span style="width:{pct:.1f}%; background:{level_color}"></span>
                    </div>
                </div>
                """
            )
        prob_rows = f'<div class="prob-list">{"".join(items)}</div>'

    st.markdown(
        _compact(
            f"""
            <div class="result-card" style="--band:{color}; --band-soft:{hex_to_rgba(color, 0.15)}">
                <div class="result-top">
                    <span class="result-label">Predicted performance category</span>
                    <span class="result-band">{html_lib.escape(band_range)}</span>
                </div>
                <div class="result-value result-value-class">{html_lib.escape(band)}</div>
                {confidence_html}
                {prob_rows}
                <div class="result-meta">
                    <span>Active Model</span><b>{html_lib.escape(model_name)}</b>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_classification_result_placeholder() -> None:
    st.markdown(
        _compact(
            f"""
            <div class="result-card result-placeholder">
                <div class="placeholder-icon-wrap">{_icon_markup("target")}</div>
                <div class="placeholder-title">Ready to classify</div>
                <div class="placeholder-text">
                    Adjust any features across the studio tabs on the left and click
                    <b>Predict Performance Category</b> to see the predicted category and confidence.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_band_guide_card() -> None:
    """Render a compact reference card showing score thresholds for each band."""
    rows_html = "".join(
        f"""
        <div class="band-guide-row">
            <span class="band-guide-name">
                <span class="prob-dot" style="background:{PERFORMANCE_COLORS[level]}"></span>
                {html_lib.escape(level)}
            </span>
            <span class="band-guide-range">{html_lib.escape(PERFORMANCE_BAND_RANGES[level])}</span>
        </div>
        """
        for level in PERFORMANCE_LEVELS
    )
    st.markdown(
        _compact(
            f"""
            <div class="panel band-guide-panel">
                <div class="panel-head">
                    <div class="panel-title">Performance category definitions</div>
                    <div class="panel-sub">Target classes from performance_category</div>
                </div>
                <div class="band-guide-list">{rows_html}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_page_footer(text: str) -> None:
    st.markdown(
        _compact(f'<div class="page-footer">{html_lib.escape(text)}</div>'),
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
