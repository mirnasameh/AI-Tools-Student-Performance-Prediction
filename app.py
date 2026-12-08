"""Streamlit entry point for the AI Student Performance application.

The app shell, navigation and visual theme live here. All data access is
delegated to ``app_data`` and all model usage to the existing ML modules via
``model_service``; no ML logic is changed by the UI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app_data import compute_kpis, load_student_data  # noqa: E402
from classification_page import render_classification_page  # noqa: E402
from dashboard_page import render_dashboard  # noqa: E402
from regression_page import render_regression_page  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",
)

# ---------------------------------------------------------------------------
# Global theme
# ---------------------------------------------------------------------------
GLOBAL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0B1020;
        --sidebar: #111827;
        --card: #151E33;
        --primary: #8B5CF6;
        --secondary: #22D3EE;
        --text: #F8FAFC;
        --muted: #94A3B8;
        --border: #273449;
        --green: #34D399;
        --amber: #FBBF24;
        --red: #F87171;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    .stApp {
        background: var(--bg);
    }

    .block-container {
        padding-top: 2.1rem;
        padding-bottom: 3.2rem;
        max-width: 1440px;
    }

    h1, h2, h3, h4, h5, h6 {
        color: var(--text);
        letter-spacing: -0.02em;
    }

    /* Hide default chrome where possible */
    #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
        visibility: hidden;
        height: 0;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* ----------------------------- Sidebar ----------------------------- */
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] .stRadio label p {
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] hr {
        border-color: var(--border);
        margin: 18px 0;
    }

    .sidebar-brand-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 2px 0 20px 0;
    }

    .brand-mark {
        width: 42px;
        height: 42px;
        border-radius: 12px;
        display: grid;
        place-items: center;
        background: linear-gradient(135deg, #8B5CF6 0%, #22D3EE 100%);
        color: #FFFFFF;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 0.02em;
        box-shadow: 0 8px 20px rgba(139, 92, 246, 0.32);
        flex: 0 0 auto;
    }

    .brand-title {
        font-size: 14px;
        font-weight: 800;
        color: var(--text);
        line-height: 1.28;
    }

    .brand-sub {
        margin-top: 3px;
        font-size: 10px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: var(--muted);
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 4px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 8px 10px 8px 12px;
        border-radius: 10px;
        border-left: 3px solid transparent;
        transition: background 0.15s ease, border-color 0.15s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(148, 163, 184, 0.10);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(139, 92, 246, 0.16);
        border-left-color: var(--primary);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF;
        font-weight: 700;
    }

    .sidebar-heading {
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        color: #64748B;
        font-weight: 700;
        margin: 18px 0 7px 0;
    }

    .sidebar-note {
        font-size: 12.2px;
        color: #CBD5E1;
        line-height: 1.72;
    }

    .sidebar-note b {
        color: #F8FAFC;
    }

    .legend-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 8px;
        vertical-align: middle;
    }

    .sidebar-footer {
        font-size: 10.8px;
        color: #64748B;
        margin-top: 22px;
        line-height: 1.55;
    }

    /* --------------------------- Page header --------------------------- */
    .page-header {
        background:
            radial-gradient(900px 260px at 8% -35%, rgba(139, 92, 246, 0.30), transparent 60%),
            radial-gradient(720px 220px at 96% -20%, rgba(34, 211, 238, 0.16), transparent 62%),
            #111827;
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 27px 30px 25px 30px;
        margin-bottom: 18px;
        box-shadow: 0 16px 42px rgba(0, 0, 0, 0.24);
        overflow: hidden;
    }

    .page-eyebrow {
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.18em;
        color: #A78BFA;
        text-transform: uppercase;
    }

    h1.page-title {
        font-size: 32px !important;
        font-weight: 800 !important;
        letter-spacing: -0.025em !important;
        line-height: 1.14 !important;
        color: var(--text) !important;
        margin: 7px 0 7px 0 !important;
    }

    .page-subtitle {
        font-size: 14px !important;
        line-height: 1.6 !important;
        color: var(--muted) !important;
        max-width: 900px;
        margin: 0 !important;
    }

    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }

    .badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(248, 250, 252, 0.04);
        border: 1px solid var(--border);
        color: #CBD5E1;
        padding: 6px 11px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 600;
        white-space: nowrap;
    }

    .badge-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }

    /* ----------------------------- KPI cards --------------------------- */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
        gap: 14px;
        margin: 4px 0 2px 0;
    }

    .kpi-card {
        position: relative;
        background: linear-gradient(180deg, #172139 0%, #151E33 62%);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 17px 18px 15px 18px;
        min-height: 126px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.24);
        overflow: hidden;
    }

    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--accent) 0%, transparent 78%);
    }

    .kpi-head {
        display: flex;
        align-items: center;
        gap: 9px;
    }

    .kpi-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: grid;
        place-items: center;
        background: var(--accent-soft);
        font-size: 15px;
        flex: 0 0 auto;
    }

    .kpi-label {
        color: var(--muted);
        font-size: 10.2px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.085em;
        line-height: 1.3;
    }

    .kpi-badge {
        margin-left: auto;
        font-size: 8.8px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--green);
        background: rgba(52, 211, 153, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.28);
        border-radius: 999px;
        padding: 3px 7px;
        white-space: nowrap;
    }

    .kpi-value {
        margin-top: 12px;
        font-size: 29px;
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: -0.03em;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .kpi-sub {
        margin-top: 5px;
        font-size: 11.7px;
        line-height: 1.42;
        color: var(--muted);
    }

    /* --------------------------- Section heads ------------------------- */
    .section-head {
        margin: 26px 0 12px 0;
    }

    .section-title {
        font-size: 18px;
        font-weight: 750;
        letter-spacing: -0.015em;
        color: var(--text);
    }

    .section-sub {
        margin-top: 3px;
        font-size: 12.4px;
        color: var(--muted);
        line-height: 1.5;
    }

    /* ----------------------------- Chart cards ------------------------- */
    [data-testid="stPlotlyChart"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 10px 12px 6px 12px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
        overflow: hidden;
    }

    .chart-caption {
        margin: 8px 2px 2px 2px;
        font-size: 11.8px;
        line-height: 1.55;
        color: var(--muted);
    }

    [data-testid="stCaptionContainer"] p {
        font-size: 11.8px;
        color: var(--muted);
        line-height: 1.55;
    }

    /* ------------------------------- Forms ----------------------------- */
    [data-testid="stForm"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 20px 22px 18px 22px;
        box-shadow: 0 12px 34px rgba(0, 0, 0, 0.25);
    }

    .form-section-head {
        margin: 19px 0 9px 0;
        padding-top: 15px;
        border-top: 1px solid #1F2A40;
    }

    .form-section-head:first-of-type {
        margin-top: 1px;
        padding-top: 0;
        border-top: none;
    }

    .form-section-title {
        font-size: 13.2px;
        font-weight: 750;
        color: var(--text);
        letter-spacing: -0.005em;
    }

    .form-section-title::before {
        content: "";
        display: inline-block;
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--primary);
        margin-right: 8px;
        vertical-align: 2px;
    }

    .form-section-sub {
        margin-top: 3px;
        font-size: 11.4px;
        color: var(--muted);
        line-height: 1.45;
    }

    label[data-testid="stWidgetLabel"] p,
    .stRadio label p,
    .stSlider label p,
    .stSelectbox label p,
    .stToggle label p {
        color: #CBD5E1;
        font-size: 12px;
        font-weight: 600;
    }

    /* ------------------------------ Buttons ---------------------------- */
    [data-testid="stFormSubmitButton"] button,
    button[kind="primary"],
    .stButton button[kind="primary"] {
        background: linear-gradient(90deg, #8B5CF6 0%, #7C3AED 100%);
        border: 1px solid #8B5CF6;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 13.5px;
        border-radius: 12px;
        padding: 0.62rem 1rem;
        box-shadow: 0 8px 22px rgba(139, 92, 246, 0.28);
        transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }

    [data-testid="stFormSubmitButton"] button:hover,
    button[kind="primary"]:hover,
    .stButton button[kind="primary"]:hover {
        background: #7C3AED;
        border-color: #7C3AED;
        color: #FFFFFF;
        transform: translateY(-1px);
        box-shadow: 0 12px 28px rgba(139, 92, 246, 0.38);
    }

    .stButton button {
        border-radius: 10px;
        border: 1px solid var(--border);
        background: var(--card);
        color: var(--text);
    }

    /* ----------------------------- Expanders --------------------------- */
    [data-testid="stExpander"] {
        background: #111827;
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
    }

    [data-testid="stExpander"] summary {
        color: var(--text);
        font-weight: 600;
        font-size: 12.5px;
    }

    [data-testid="stExpander"] summary:hover {
        color: #FFFFFF;
    }

    /* ---------------------------- Result card -------------------------- */
    .result-card {
        background:
            radial-gradient(420px 190px at 100% 0%, var(--band-soft), transparent 65%),
            var(--card);
        border: 1px solid var(--band);
        border-radius: 20px;
        padding: 21px 21px 17px 21px;
        min-height: 228px;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.26);
    }

    .result-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
    }

    .result-label {
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--muted);
    }

    .result-band {
        font-size: 9.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--band);
        background: var(--band-soft);
        border: 1px solid var(--band);
        border-radius: 999px;
        padding: 4px 8px;
        white-space: nowrap;
    }

    .result-value {
        margin: 15px 0 10px 0;
        font-size: 52px;
        font-weight: 800;
        line-height: 0.98;
        letter-spacing: -0.05em;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .result-value span {
        margin-left: 5px;
        font-size: 16px;
        font-weight: 600;
        letter-spacing: 0;
        color: var(--muted);
    }

    .score-meter {
        height: 8px;
        border-radius: 999px;
        background: #0B1020;
        border: 1px solid var(--border);
        overflow: hidden;
    }

    .score-meter span {
        display: block;
        height: 100%;
        border-radius: 999px;
    }

    .result-range {
        margin-top: 12px;
        font-size: 11.8px;
        color: #CBD5E1;
    }

    .result-range b {
        color: var(--text);
    }

    .result-range span {
        color: var(--muted);
    }

    .result-meta {
        margin-top: 14px;
        padding-top: 11px;
        border-top: 1px solid var(--border);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        font-size: 10.8px;
        color: var(--muted);
    }

    .result-meta b {
        color: var(--text);
        font-weight: 600;
        text-align: right;
    }

    .result-placeholder {
        border-style: dashed;
        border-color: var(--border);
        background: #111827;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        min-height: 228px;
    }

    .placeholder-icon {
        font-size: 30px;
        margin-bottom: 8px;
    }

    .placeholder-title {
        font-size: 16px;
        font-weight: 750;
        color: var(--text);
        margin-bottom: 5px;
    }

    .placeholder-text {
        font-size: 11.8px;
        line-height: 1.55;
        color: var(--muted);
        max-width: 270px;
    }

    .placeholder-text b {
        color: #E2E8F0;
    }

    /* -------------------------- Tables / panels ------------------------ */
    .panel {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 17px 19px 15px 19px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
    }

    .panel-head {
        margin-bottom: 12px;
    }

    .panel-title {
        font-size: 14px;
        font-weight: 750;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .panel-sub {
        margin-top: 3px;
        font-size: 11.2px;
        color: var(--muted);
    }

    .panel-foot {
        margin-top: 11px;
        font-size: 11px;
        line-height: 1.5;
        color: var(--muted);
    }

    .table-wrap {
        overflow-x: auto;
    }

    .data-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12.2px;
    }

    .data-table th {
        text-align: left;
        padding: 7px 9px;
        color: var(--muted);
        font-size: 9.8px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        border-bottom: 1px solid var(--border);
        white-space: nowrap;
    }

    .data-table td {
        padding: 10px 9px;
        color: #E2E8F0;
        border-bottom: 1px solid rgba(39, 52, 73, 0.55);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }

    .data-table tr:last-child td {
        border-bottom: none;
    }

    .data-table tr.best-row td {
        background: rgba(139, 92, 246, 0.10);
        color: var(--text);
    }

    .data-table tr.best-row td:first-child {
        border-left: 2px solid var(--primary);
        border-radius: 6px 0 0 6px;
    }

    .data-table tr.best-row td:last-child {
        border-radius: 0 6px 6px 0;
    }

    /* --------------------------- Class legend -------------------------- */
    .class-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        margin: 3px 0 11px 2px;
    }

    .class-chip {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 11.2px;
        font-weight: 600;
        color: #CBD5E1;
    }

    .class-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }

    /* --------------------------- Main controls ------------------------- */
    [data-testid="stMain"] [role="radiogroup"] {
        flex-wrap: wrap;
        gap: 8px;
    }

    [data-testid="stMain"] [role="radiogroup"] label {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 11px;
        padding: 9px 15px;
        transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    }

    [data-testid="stMain"] [role="radiogroup"] label:hover {
        border-color: #4C1D95;
    }

    [data-testid="stMain"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(139, 92, 246, 0.16);
        border-color: var(--primary);
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.11);
    }

    [data-testid="stMain"] [role="radiogroup"] label p {
        color: #E2E8F0;
        font-weight: 600;
        font-size: 12.5px;
    }

    [data-testid="stMain"] [role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF;
    }

    [data-baseweb="select"] > div {
        background: #111827;
        border-color: var(--border);
        border-radius: 10px;
    }

    [data-baseweb="select"] > div:hover {
        border-color: #4C1D95;
    }

    /* ----------------------------- Responsive -------------------------- */
    @media (max-width: 1100px) {
        h1.page-title { font-size: 27px !important; }
        .kpi-value { font-size: 26px; }
    }

    @media (max-width: 900px) {
        .block-container {
            padding-left: 0.9rem;
            padding-right: 0.9rem;
            padding-top: 1.4rem;
        }

        .page-header {
            padding: 20px 19px;
            border-radius: 18px;
        }

        h1.page-title { font-size: 23px !important; }

        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.8rem !important;
        }

        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }

        .kpi-grid {
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        }
    }
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load data once (cached, centralised in app_data)
# ---------------------------------------------------------------------------
with st.spinner("Loading student dataset…"):
    try:
        df = load_student_data()
    except Exception as exc:  # noqa: BLE001 - surface a friendly message in the UI
        st.error(f"Could not load the dataset.\n\n{exc}")
        st.stop()

kpis = compute_kpis(df)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-wrap">
            <div class="brand-mark">AI</div>
            <div>
                <div class="brand-title">AI Student Performance Analytics</div>
                <div class="brand-sub">Analytics workspace</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page_param = str(st.query_params.get("page", "dashboard")).lower()
    page_index = {
        "dashboard": 0,
        "regression": 1,
        "classification": 2,
    }.get(page_param, 0)

    page = st.radio(
        "Navigation",
        [
            "📊 Dashboard",
            "📈 Regression",
            "🎯 Classification",
        ],
        index=page_index,
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.markdown("<hr/>", unsafe_allow_html=True)

    original_columns = df.shape[1] - 2  # exclude derived performance_level / ai_adopter
    st.markdown('<div class="sidebar-heading">Dataset</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sidebar-note"><b>cleaned_dataset.xlsx</b><br>'
        f"{kpis['total_students']:,} students · {original_columns} columns<br>"
        f"{kpis['ai_adopters']:,} AI adopters · {kpis['pass_rate']:.1f}% pass rate</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-heading">Performance bands</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-note">'
        '<span class="legend-dot" style="background:#F87171"></span>Low &lt; 60<br>'
        '<span class="legend-dot" style="background:#FBBF24"></span>Average 60–&lt;80<br>'
        '<span class="legend-dot" style="background:#34D399"></span>High ≥ 80'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-heading">Models</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-note">'
        "<b>Regression</b> · Linear, Random Forest<br>"
        "<b>Classification</b> · Logistic, KNN</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-footer">Source: data/cleaned_dataset.xlsx<br>'
        "All statistics and metrics computed live.</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
if page.startswith("📊"):
    render_dashboard(df, kpis)
elif page.startswith("📈"):
    render_regression_page()
else:
    render_classification_page()
