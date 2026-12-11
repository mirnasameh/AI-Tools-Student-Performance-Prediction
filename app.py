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
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global theme
# ---------------------------------------------------------------------------
GLOBAL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    :root {
        --bg: #090B10;
        --sidebar: #0C0F16;
        --card: #111520;
        --card-elevated: #171C2B;
        --input-bg: #0A0D14;
        --primary: #6D5CE7;
        --primary-hover: #5E4CD8;
        --primary-soft: rgba(124, 106, 242, 0.11);
        --secondary: #4AB8C4;
        --text: #F3F4F6;
        --text-secondary: #CBD5E1;
        --muted: #94A3B8;
        --subtle: #64748B;
        --border: #1E2433;
        --border-hover: #2C344A;
        --green: #34B387;
        --amber: #D99B38;
        --red: #D96B70;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }

    .stApp {
        background: var(--bg);
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    h1, h2, h3, h4, h5, h6 {
        color: var(--text);
        letter-spacing: -0.02em;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 7px; height: 7px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: #1E273B; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #2E3A54; }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
        visibility: hidden;
        height: 0;
    }

    header[data-testid="stHeader"] {
        background: transparent;
        height: 2rem;
    }

    /* ----------------------- Top Workspace Bar ------------------------- */
    .st-key-top_workspace_bar {
        background: var(--sidebar);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 8px 14px;
        margin-bottom: 14px;
    }

    .top-bar-breadcrumb {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 12.5px;
        color: var(--muted);
        padding-top: 3px;
    }

    .top-bar-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--secondary);
        flex: 0 0 auto;
    }

    .top-bar-brand {
        font-weight: 600;
        color: var(--text);
    }

    .top-bar-sep {
        color: #475569;
    }

    .top-bar-current {
        color: var(--muted);
        font-weight: 500;
    }

    /* ----------------------------- Sidebar ----------------------------- */
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 0 !important;
    }

    [data-testid="stSidebarHeader"] {
        height: 2.1rem;
        min-height: 2.1rem;
        padding: 0.4rem 0.75rem 0 0.75rem !important;
        margin-bottom: 0 !important;
    }

    [data-testid="stSidebarUserContent"] {
        padding-top: 0.25rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] .stRadio label p {
        color: var(--text-secondary);
    }

    .sidebar-brand-wrap {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 0 0 18px 0;
        padding: 0 2px 14px 2px;
        border-bottom: 1px solid var(--border);
    }

    .brand-mark {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        display: grid;
        place-items: center;
        background: var(--card-elevated);
        border: 1px solid var(--border-hover);
        color: var(--secondary);
        flex: 0 0 auto;
    }

    .brand-mark svg {
        width: 17px;
        height: 17px;
    }

    .brand-title {
        font-size: 13.5px;
        font-weight: 700;
        color: var(--text);
        line-height: 1.25;
        letter-spacing: -0.01em;
    }

    .brand-sub {
        margin-top: 2px;
        font-size: 10.5px;
        font-weight: 500;
        color: var(--subtle);
    }

    .sidebar-nav-label {
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--subtle);
        font-weight: 600;
        margin: 0 0 6px 4px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 2px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 7px 10px;
        border-radius: 8px;
        border: 1px solid transparent;
        transition: background-color 0.14s ease, border-color 0.14s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.035);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: var(--card-elevated);
        border-color: var(--border);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: var(--text);
        font-weight: 600;
    }

    .sidebar-section {
        margin-top: 16px;
        padding-top: 14px;
        border-top: 1px solid var(--border);
    }

    .sidebar-heading {
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--subtle);
        font-weight: 600;
        margin: 0 0 7px 0;
    }

    .sidebar-note {
        font-size: 12px;
        color: var(--muted);
        line-height: 1.65;
    }

    .sidebar-note b {
        color: var(--text);
        font-weight: 600;
    }

    .legend-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        margin-right: 8px;
        vertical-align: middle;
    }

    .sidebar-footer {
        font-size: 11px;
        color: var(--subtle);
        margin-top: 18px;
        padding-top: 12px;
        border-top: 1px solid var(--border);
        line-height: 1.5;
    }

    /* --------------------------- Page header --------------------------- */
    .page-header {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 14px;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }

    .page-header-main {
        max-width: 780px;
    }

    .page-eyebrow {
        font-size: 10.5px;
        font-weight: 600;
        letter-spacing: 0.1em;
        color: var(--secondary);
        text-transform: uppercase;
    }

    h1.page-title {
        font-size: 23px !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em !important;
        line-height: 1.2 !important;
        color: var(--text) !important;
        margin: 4px 0 5px 0 !important;
    }

    .page-subtitle {
        font-size: 13px !important;
        line-height: 1.5 !important;
        color: var(--muted) !important;
        margin: 0 !important;
    }

    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
    }

    .badge {
        display: inline-flex;
        align-items: center;
        background: var(--input-bg);
        border: 1px solid var(--border);
        color: var(--text-secondary);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11.5px;
        font-weight: 500;
        white-space: nowrap;
    }

    /* ----------------------------- KPI cards --------------------------- */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 12px;
        margin: 0 0 16px 0;
    }

    .kpi-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 14px 16px;
        transition: border-color 0.15s ease;
    }

    .kpi-card:hover {
        border-color: var(--border-hover);
    }

    .kpi-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
    }

    .kpi-icon {
        width: 16px;
        height: 16px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        opacity: 0.88;
        flex: 0 0 auto;
    }

    .kpi-icon svg {
        width: 16px;
        height: 16px;
    }

    .kpi-label {
        color: var(--muted);
        font-size: 11.5px;
        font-weight: 500;
        line-height: 1.3;
    }

    .kpi-value-row {
        display: flex;
        align-items: baseline;
        gap: 8px;
        margin-top: 8px;
    }

    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 23px;
        font-weight: 600;
        line-height: 1.1;
        letter-spacing: -0.02em;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .kpi-badge {
        font-size: 10px;
        font-weight: 600;
        color: var(--green);
        background: rgba(52, 179, 135, 0.10);
        border: 1px solid rgba(52, 179, 135, 0.24);
        border-radius: 5px;
        padding: 1px 6px;
        white-space: nowrap;
    }

    .kpi-sub {
        margin-top: 5px;
        font-size: 11.5px;
        line-height: 1.4;
        color: var(--subtle);
    }

    /* --------------------------- Section heads ------------------------- */
    .section-head {
        margin: 22px 0 10px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--border);
    }

    .section-title {
        font-size: 15px;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: var(--text);
    }

    .section-sub {
        margin-top: 2px;
        font-size: 12px;
        color: var(--muted);
        line-height: 1.45;
    }

    /* ---------------------------- Bento cards -------------------------- */
    [class*="st-key-bento_"],
    [class*="st-key-model_toolbar_"] {
        background: var(--card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        padding: 14px 16px 12px 16px !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease;
    }

    [class*="st-key-bento_"]:hover {
        border-color: var(--border-hover) !important;
    }

    [class*="st-key-model_toolbar_"] {
        margin-bottom: 14px !important;
        padding: 12px 16px !important;
    }

    .bento-card-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding-bottom: 9px;
        margin-bottom: 2px;
        border-bottom: 1px solid var(--border);
    }

    .bento-card-title {
        font-size: 13.5px;
        font-weight: 600;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .bento-card-tag {
        font-size: 10.5px;
        font-weight: 500;
        color: var(--muted);
        background: var(--input-bg);
        border: 1px solid var(--border);
        border-radius: 5px;
        padding: 2px 8px;
        white-space: nowrap;
    }

    .bento-card-foot {
        margin-top: 2px;
        padding-top: 9px;
        border-top: 1px solid var(--border);
        font-size: 11.5px;
        line-height: 1.48;
        color: var(--muted);
    }

    /* Keep Plotly transparent inside cards */
    [class*="st-key-bento_"] [data-testid="stPlotlyChart"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        border-radius: 0 !important;
    }

    [data-testid="stCaptionContainer"] p {
        font-size: 11.5px;
        color: var(--muted);
        line-height: 1.5;
    }

    /* ---------------------- Segmented Controls ------------------------- */
    [data-testid="stBaseButtonGroup"],
    [data-baseweb="button-group"] {
        background: var(--input-bg);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 3px;
        gap: 3px;
    }

    [data-testid="stBaseButtonGroup"] button,
    [data-baseweb="button-group"] button {
        border-radius: 6px !important;
        border: 1px solid transparent !important;
        font-size: 12px !important;
        font-weight: 500 !important;
        color: var(--muted) !important;
        padding: 5px 12px !important;
        transition: background-color 0.14s ease, color 0.14s ease !important;
    }

    [data-testid="stBaseButtonGroup"] button:hover,
    [data-baseweb="button-group"] button:hover {
        color: var(--text) !important;
    }

    [data-testid="stBaseButtonGroup"] button[aria-pressed="true"],
    [data-baseweb="button-group"] button[aria-pressed="true"] {
        background: var(--card-elevated) !important;
        border-color: var(--border-hover) !important;
        color: var(--text) !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }

    /* ------------------------------- Forms ----------------------------- */
    [data-testid="stForm"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: none;
    }

    .studio-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 8px;
    }

    .studio-title {
        font-size: 14px;
        font-weight: 600;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .studio-sub {
        font-size: 11.8px;
        color: var(--muted);
        margin-top: 2px;
    }

    .studio-pill {
        font-size: 11px;
        font-weight: 500;
        color: var(--muted);
        background: var(--input-bg);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 3px 9px;
        white-space: nowrap;
    }

    /* Clean underline tabs inside studio */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 16px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 0;
        margin-bottom: 12px;
    }

    [data-testid="stTabs"] [role="tab"] {
        background: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        padding: 8px 2px;
        font-size: 12.5px;
        font-weight: 500;
        color: var(--muted);
        transition: color 0.14s ease, border-color 0.14s ease;
    }

    [data-testid="stTabs"] [role="tab"]:hover {
        color: var(--text);
    }

    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: transparent;
        border-bottom-color: var(--primary);
        color: var(--text);
        font-weight: 600;
    }

    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        display: none;
    }

    .form-section-head {
        margin: 12px 0 8px 0;
        padding-top: 10px;
        border-top: 1px solid var(--border);
    }

    .form-section-head:first-of-type {
        margin-top: 2px;
        padding-top: 0;
        border-top: none;
    }

    .form-section-title {
        font-size: 12.5px;
        font-weight: 600;
        color: var(--text);
    }

    .form-section-sub {
        margin-top: 2px;
        font-size: 11.4px;
        color: var(--subtle);
    }

    label[data-testid="stWidgetLabel"] p,
    .stRadio label p,
    .stSlider label p,
    .stSelectbox label p,
    .stToggle label p {
        color: var(--text-secondary);
        font-size: 12px;
        font-weight: 500;
    }

    /* ------------------------------ Buttons ---------------------------- */
    [data-testid="stFormSubmitButton"] button,
    button[kind="primary"],
    .stButton button[kind="primary"] {
        background: var(--primary);
        border: 1px solid rgba(167, 139, 250, 0.35);
        color: #FFFFFF;
        font-weight: 600;
        font-size: 13px;
        border-radius: 8px;
        padding: 0.58rem 1rem;
        margin-top: 10px;
        box-shadow: none;
        transition: background-color 0.14s ease, border-color 0.14s ease;
    }

    [data-testid="stFormSubmitButton"] button:hover,
    button[kind="primary"]:hover,
    .stButton button[kind="primary"]:hover {
        background: var(--primary-hover);
        border-color: rgba(167, 139, 250, 0.55);
        color: #FFFFFF;
    }

    .stButton button {
        border-radius: 8px;
        border: 1px solid var(--border);
        background: var(--card);
        color: var(--text);
    }

    /* ----------------------------- Expanders --------------------------- */
    [data-testid="stExpander"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
        margin-top: 12px;
    }

    [data-testid="stExpander"] summary {
        color: var(--text);
        font-weight: 500;
        font-size: 12.5px;
    }

    /* ---------------------------- Result card -------------------------- */
    .result-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-top: 2px solid var(--band);
        border-radius: 10px;
        padding: 18px 18px 15px 18px;
        min-height: 210px;
        margin-bottom: 12px;
    }

    .result-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
    }

    .result-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--muted);
    }

    .result-band {
        font-size: 10.5px;
        font-weight: 600;
        color: var(--band);
        background: var(--band-soft);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 5px;
        padding: 2px 8px;
        white-space: nowrap;
    }

    .result-value {
        margin: 12px 0 10px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 36px;
        font-weight: 600;
        line-height: 1.05;
        letter-spacing: -0.03em;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .result-value span {
        margin-left: 4px;
        font-size: 14px;
        font-weight: 500;
        letter-spacing: 0;
        color: var(--subtle);
    }

    .result-value-class {
        font-family: 'Inter', sans-serif;
        font-size: 30px;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--band);
    }

    .score-meter-wrap {
        margin-bottom: 12px;
    }

    .score-scale {
        position: relative;
        height: 14px;
        margin-top: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9.5px;
        color: var(--subtle);
    }

    .score-scale span {
        position: absolute;
        transform: translateX(-50%);
    }

    .score-scale span:first-child {
        left: 0;
        transform: none;
    }

    .score-scale span:last-child {
        transform: translateX(-100%);
    }

    .prob-list {
        margin-top: 12px;
        display: flex;
        flex-direction: column;
        gap: 9px;
    }

    .prob-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 11.5px;
        color: var(--text-secondary);
        margin-bottom: 4px;
    }

    .prob-name {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-weight: 500;
    }

    .prob-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
        flex: 0 0 auto;
    }

    .prob-head b {
        font-family: 'JetBrains Mono', monospace;
        color: var(--text);
        font-size: 11.2px;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }

    .score-meter {
        height: 6px;
        border-radius: 999px;
        background: var(--input-bg);
        border: 1px solid var(--border);
        overflow: hidden;
    }

    .score-meter span {
        display: block;
        height: 100%;
        border-radius: 999px;
    }

    .result-range {
        margin-top: 8px;
        font-size: 12px;
        color: var(--text-secondary);
    }

    .result-range b { color: var(--text); }
    .result-range span { color: var(--muted); }

    .result-meta {
        margin-top: 14px;
        padding-top: 10px;
        border-top: 1px solid var(--border);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        font-size: 11.5px;
        color: var(--muted);
    }

    .result-meta b {
        color: var(--text);
        font-weight: 600;
        text-align: right;
    }

    .result-placeholder {
        border: 1px dashed var(--border-hover);
        background: var(--card);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        min-height: 210px;
    }

    .placeholder-icon-wrap {
        width: 38px;
        height: 38px;
        border-radius: 8px;
        display: grid;
        place-items: center;
        background: var(--card-elevated);
        border: 1px solid var(--border);
        color: var(--muted);
        margin-bottom: 10px;
    }

    .placeholder-icon-wrap svg {
        width: 18px;
        height: 18px;
    }

    .placeholder-title {
        font-size: 14px;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 4px;
    }

    .placeholder-text {
        font-size: 12px;
        line-height: 1.5;
        color: var(--muted);
        max-width: 260px;
    }

    .placeholder-text b { color: var(--text); }

    /* -------------------------- Tables / panels ------------------------ */
    .panel {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 15px 16px 14px 16px;
    }

    .band-guide-panel { margin-top: 2px; }

    .band-guide-list {
        display: flex;
        flex-direction: column;
        gap: 7px;
    }

    .band-guide-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 10px;
        border-radius: 7px;
        background: var(--input-bg);
        border: 1px solid var(--border);
        font-size: 12px;
    }

    .band-guide-name {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-weight: 500;
        color: var(--text);
    }

    .band-guide-range {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        color: var(--muted);
    }

    .panel-head { margin-bottom: 11px; }
    .panel-title { font-size: 13.5px; font-weight: 600; color: var(--text); }
    .panel-sub { margin-top: 2px; font-size: 11.5px; color: var(--muted); }
    .panel-foot { margin-top: 11px; font-size: 11.5px; line-height: 1.48; color: var(--muted); }

    .table-wrap { overflow-x: auto; }
    .data-table { width: 100%; border-collapse: collapse; font-size: 12.2px; }

    .data-table th {
        text-align: left;
        padding: 7px 9px;
        color: var(--subtle);
        font-size: 10.5px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        border-bottom: 1px solid var(--border);
        white-space: nowrap;
    }

    .data-table td {
        padding: 10px 9px;
        color: var(--text-secondary);
        border-bottom: 1px solid var(--border);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }

    .data-table tr:last-child td { border-bottom: none; }

    .data-table tbody tr:hover td {
        background: rgba(255, 255, 255, 0.02);
    }

    .data-table tr.best-row td {
        background: var(--primary-soft);
        color: var(--text);
        font-weight: 600;
    }

    .data-table tr.best-row td:first-child {
        border-left: 2px solid var(--secondary);
    }

    /* --------------------------- Main controls ------------------------- */
    [data-baseweb="select"] > div {
        background: var(--input-bg);
        border-color: var(--border);
        border-radius: 8px;
        transition: border-color 0.14s ease;
    }

    [data-baseweb="select"] > div:hover {
        border-color: var(--border-hover);
    }

    [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
        background: var(--secondary) !important;
        border: 2px solid var(--bg) !important;
    }

    /* ----------------------------- Footer ------------------------------ */
    .page-footer {
        margin-top: 24px;
        padding-top: 12px;
        border-top: 1px solid var(--border);
        font-size: 11.5px;
        color: var(--subtle);
    }

    /* ----------------------------- Responsive -------------------------- */
    @media (min-width: 901px) {
        [data-testid="stColumn"]:has(.result-card) {
            position: sticky;
            top: 1.25rem;
            align-self: flex-start;
        }
    }

    @media (max-width: 900px) {
        .block-container {
            padding-left: 0.9rem;
            padding-right: 0.9rem;
            padding-top: 1rem;
        }

        .page-header {
            padding: 16px;
        }

        h1.page-title { font-size: 20px !important; }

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
# Navigation state (synced between top bar, sidebar, and URL query params)
# ---------------------------------------------------------------------------
PAGE_OPTIONS = ["Dashboard", "Regression", "Classification"]
PAGE_LABELS = {
    "Dashboard": "Overview Dashboard",
    "Regression": "Score Regression",
    "Classification": "Band Classification",
}

if "active_page" not in st.session_state:
    page_param = str(st.query_params.get("page", "dashboard")).lower()
    initial_page = {
        "dashboard": "Dashboard",
        "regression": "Regression",
        "classification": "Classification",
    }.get(page_param, "Dashboard")
    st.session_state["active_page"] = initial_page
    st.session_state["sidebar_nav"] = initial_page
    st.session_state["top_nav"] = initial_page


def _sync_from_sidebar() -> None:
    chosen = st.session_state["sidebar_nav"]
    st.session_state["active_page"] = chosen
    st.session_state["top_nav"] = chosen


def _sync_from_top() -> None:
    chosen = st.session_state.get("top_nav") or st.session_state["active_page"]
    st.session_state["active_page"] = chosen
    st.session_state["sidebar_nav"] = chosen


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-wrap">
            <div class="brand-mark">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                    <path d="M2 17l10 5 10-5"/>
                    <path d="M2 12l10 5 10-5"/>
                </svg>
            </div>
            <div>
                <div class="brand-title">AI Student Analytics</div>
                <div class="brand-sub">Performance &amp; ML</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-nav-label">Workspace</div>', unsafe_allow_html=True)
    st.radio(
        "Navigation",
        PAGE_OPTIONS,
        label_visibility="collapsed",
        key="sidebar_nav",
        on_change=_sync_from_sidebar,
    )

    original_columns = df.shape[1] - 2  # exclude derived performance_level / ai_adopter
    st.markdown(
        f"""
        <div class="sidebar-section">
            <div class="sidebar-heading">Dataset</div>
            <div class="sidebar-note">
                <b>cleaned_dataset.xlsx</b><br>
                {kpis['total_students']:,} students · {original_columns} columns<br>
                {kpis['ai_adopters']:,} AI adopters · {kpis['pass_rate']:.1f}% pass rate
            </div>
        </div>
        <div class="sidebar-section">
            <div class="sidebar-heading">Performance bands</div>
            <div class="sidebar-note">
                <span class="legend-dot" style="background:#D96B70"></span>Low &lt; 60<br>
                <span class="legend-dot" style="background:#D99B38"></span>Average 60–&lt;80<br>
                <span class="legend-dot" style="background:#34B387"></span>High ≥ 80
            </div>
        </div>
        <div class="sidebar-section">
            <div class="sidebar-heading">Models</div>
            <div class="sidebar-note">
                <b>Regression</b> · Linear, Random Forest<br>
                <b>Classification</b> · Logistic, KNN
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-footer">Source: data/cleaned_dataset.xlsx<br>'
        "Metrics computed live from dataset.</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Top Workspace Bar
# ---------------------------------------------------------------------------
active_page = st.session_state["active_page"]
st.query_params["page"] = active_page.lower()

with st.container(key="top_workspace_bar"):
    bar_left, bar_right = st.columns([1.2, 1], vertical_alignment="center")
    with bar_left:
        st.markdown(
            f"""
            <div class="top-bar-breadcrumb">
                <span class="top-bar-dot"></span>
                <span class="top-bar-brand">AI Student Analytics</span>
                <span class="top-bar-sep">/</span>
                <span class="top-bar-current">{PAGE_LABELS[active_page]}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bar_right:
        st.segmented_control(
            "Workspace view",
            PAGE_OPTIONS,
            selection_mode="single",
            required=True,
            label_visibility="collapsed",
            key="top_nav",
            on_change=_sync_from_top,
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
if active_page == "Dashboard":
    render_dashboard(df, kpis)
elif active_page == "Regression":
    render_regression_page()
else:
    render_classification_page()
