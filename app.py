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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    :root {
        --bg: #04060D;
        --sidebar: #070A12;
        --card: #0B101D;
        --card-elevated: #10172A;
        --primary: #8B5CF6;
        --primary-bright: #A78BFA;
        --secondary: #22D3EE;
        --text: #F8FAFC;
        --muted: #8A98B1;
        --border: #161F33;
        --border-subtle: rgba(148, 163, 184, 0.10);
        --green: #34D399;
        --amber: #FBBF24;
        --red: #F87171;
        --ease: cubic-bezier(0.22, 1, 0.36, 1);
    }

    @keyframes fadeSlideUp {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes pulseDot {
        0%, 100% {
            box-shadow: 0 0 0 0 rgba(34, 211, 238, 0.55);
        }
        60% {
            box-shadow: 0 0 0 6px rgba(34, 211, 238, 0);
        }
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }

    .stApp {
        background:
            radial-gradient(960px 520px at 10% -10%, rgba(124, 58, 237, 0.14), transparent 60%),
            radial-gradient(820px 440px at 96% -8%, rgba(6, 182, 212, 0.10), transparent 58%),
            var(--bg);
    }

    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 3.5rem;
        max-width: 1420px;
    }

    h1, h2, h3, h4, h5, h6 {
        color: var(--text);
        letter-spacing: -0.022em;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #04060D; }
    ::-webkit-scrollbar-thumb { background: #192238; border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: #293759; }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
        visibility: hidden;
        height: 0;
    }

    header[data-testid="stHeader"] {
        background: transparent;
        height: 2.2rem;
    }

    /* ----------------------- Top Workspace Bar ------------------------- */
    .st-key-top_workspace_bar {
        background: rgba(7, 10, 18, 0.88);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 10px 16px;
        margin-bottom: 16px;
        backdrop-filter: blur(16px);
        box-shadow:
            0 14px 36px rgba(0, 0, 0, 0.45),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }

    .top-bar-breadcrumb {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 12.5px;
        color: var(--muted);
        padding-top: 4px;
    }

    .top-bar-brand {
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .top-bar-sep {
        color: #475569;
    }

    .top-bar-current {
        color: var(--secondary);
        font-weight: 600;
    }

    /* ----------------------------- Sidebar ----------------------------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #070A12 0%, #04060C 100%);
        border-right: 1px solid var(--border-subtle);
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
        padding-top: 0.2rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] .stRadio label p {
        color: #E2E8F0;
    }

    .sidebar-brand-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 0 0 20px 0;
        padding: 12px 13px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid var(--border-subtle);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }

    .brand-mark {
        width: 40px;
        height: 40px;
        border-radius: 11px;
        display: grid;
        place-items: center;
        background: linear-gradient(135deg, #8B5CF6 0%, #22D3EE 100%);
        color: #FFFFFF;
        box-shadow: 0 8px 22px rgba(139, 92, 246, 0.34);
        flex: 0 0 auto;
    }

    .brand-mark svg {
        width: 20px;
        height: 20px;
    }

    .brand-title {
        font-size: 13.8px;
        font-weight: 800;
        color: var(--text);
        line-height: 1.24;
        letter-spacing: -0.015em;
    }

    .brand-sub {
        margin-top: 3px;
        font-size: 9.8px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: var(--secondary);
    }

    .sidebar-nav-label {
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.16em;
        color: #64748B;
        font-weight: 700;
        margin: 0 0 8px 4px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 6px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 10px 12px;
        border-radius: 11px;
        border: 1px solid transparent;
        border-left: 3px solid transparent;
        transition: background 0.18s var(--ease), border-color 0.18s var(--ease), transform 0.18s var(--ease);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(148, 163, 184, 0.08);
        border-color: rgba(148, 163, 184, 0.12);
        transform: translateX(2px);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.22) 0%, rgba(34, 211, 238, 0.08) 100%);
        border-color: rgba(139, 92, 246, 0.30);
        border-left-color: var(--secondary);
        box-shadow: 0 6px 18px rgba(8, 12, 24, 0.35);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF;
        font-weight: 700;
    }

    .sidebar-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--border-subtle), transparent);
        margin: 18px 0;
    }

    .sidebar-card {
        background: rgba(11, 16, 29, 0.86);
        border: 1px solid var(--border-subtle);
        border-radius: 13px;
        padding: 12px 13px;
        margin-bottom: 10px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    }

    .sidebar-heading {
        font-size: 9.8px;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        color: #64748B;
        font-weight: 700;
        margin: 0 0 7px 0;
    }

    .sidebar-note {
        font-size: 12px;
        color: #CBD5E1;
        line-height: 1.68;
    }

    .sidebar-note b {
        color: #F8FAFC;
        font-weight: 600;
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
        font-size: 10.6px;
        color: #64748B;
        margin-top: 14px;
        padding-top: 12px;
        border-top: 1px solid var(--border-subtle);
        line-height: 1.55;
    }

    /* --------------------------- Page header --------------------------- */
    .page-header {
        position: relative;
        background-color: #070B15;
        background-image:
            radial-gradient(840px 260px at 6% -30%, rgba(124, 58, 237, 0.28), transparent 62%),
            radial-gradient(640px 240px at 96% -20%, rgba(6, 182, 212, 0.18), transparent 60%),
            radial-gradient(rgba(148, 163, 184, 0.08) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 22px 22px;
        border: 1px solid rgba(139, 92, 246, 0.22);
        border-radius: 22px;
        padding: 25px 28px 23px 28px;
        margin-bottom: 18px;
        box-shadow:
            0 24px 60px rgba(0, 0, 0, 0.55),
            inset 0 1px 0 rgba(255, 255, 255, 0.06);
        overflow: hidden;
        animation: fadeSlideUp 0.45s var(--ease) both;
    }

    .page-header::after {
        content: "";
        position: absolute;
        top: 0;
        left: 28px;
        right: 28px;
        height: 1.5px;
        background: linear-gradient(90deg, transparent, rgba(167, 139, 250, 0.65), rgba(34, 211, 238, 0.60), transparent);
    }

    .page-header-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
    }

    .page-eyebrow {
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.18em;
        color: var(--primary-bright);
        text-transform: uppercase;
    }

    .live-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 10.8px;
        font-weight: 600;
        color: #E2E8F0;
        background: rgba(8, 12, 24, 0.72);
        border: 1px solid rgba(34, 211, 238, 0.25);
        backdrop-filter: blur(8px);
    }

    .live-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--secondary);
        animation: pulseDot 2.4s infinite;
    }

    h1.page-title {
        font-size: 31px !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em !important;
        line-height: 1.14 !important;
        color: var(--text) !important;
        margin: 8px 0 8px 0 !important;
    }

    .page-subtitle {
        font-size: 13.8px !important;
        line-height: 1.6 !important;
        color: #CBD5E1 !important;
        max-width: 880px;
        margin: 0 !important;
    }

    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 15px;
    }

    .badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(8, 12, 24, 0.55);
        border: 1px solid var(--border-subtle);
        color: #E2E8F0;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 11.4px;
        font-weight: 600;
        white-space: nowrap;
        backdrop-filter: blur(6px);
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
        margin: 4px 0 12px 0;
    }

    .kpi-card {
        position: relative;
        background: linear-gradient(180deg, rgba(16, 23, 42, 0.90) 0%, rgba(10, 14, 26, 0.98) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 18px;
        padding: 17px 18px 15px 18px;
        min-height: 124px;
        box-shadow:
            0 16px 38px rgba(0, 0, 0, 0.44),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        overflow: hidden;
        transition: transform 0.22s var(--ease), border-color 0.22s var(--ease), box-shadow 0.22s var(--ease);
        animation: fadeSlideUp 0.5s var(--ease) both;
    }

    .kpi-card:nth-child(2) { animation-delay: 0.04s; }
    .kpi-card:nth-child(3) { animation-delay: 0.08s; }
    .kpi-card:nth-child(4) { animation-delay: 0.12s; }
    .kpi-card:nth-child(5) { animation-delay: 0.16s; }

    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(167, 139, 250, 0.36);
        box-shadow:
            0 18px 38px rgba(0, 0, 0, 0.34),
            0 0 26px rgba(139, 92, 246, 0.12);
    }

    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2.5px;
        background: linear-gradient(90deg, var(--accent) 0%, transparent 82%);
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
        border: 1px solid rgba(255, 255, 255, 0.06);
        flex: 0 0 auto;
    }

    .kpi-icon svg {
        width: 17px;
        height: 17px;
    }

    .kpi-label {
        color: var(--muted);
        font-size: 10.2px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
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
        padding: 3px 8px;
        white-space: nowrap;
    }

    .kpi-value {
        margin-top: 12px;
        font-family: 'JetBrains Mono', 'Plus Jakarta Sans', sans-serif;
        font-size: 28px;
        font-weight: 700;
        line-height: 1.06;
        letter-spacing: -0.03em;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .kpi-sub {
        margin-top: 6px;
        font-size: 11.6px;
        line-height: 1.42;
        color: var(--muted);
    }

    /* -------------------------- Insight strip -------------------------- */
    .insight-strip {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
        gap: 14px;
        margin: 10px 0 18px 0;
    }

    .insight-pill-card {
        background: linear-gradient(135deg, var(--accent-soft) 0%, rgba(9, 13, 24, 0.96) 70%);
        border: 1px solid var(--border-subtle);
        border-radius: 15px;
        padding: 13px 16px;
        box-shadow:
            0 12px 30px rgba(0, 0, 0, 0.36),
            inset 0 1px 0 rgba(255, 255, 255, 0.04);
        animation: fadeSlideUp 0.55s var(--ease) both;
        transition: border-color 0.2s var(--ease), transform 0.2s var(--ease);
    }

    .insight-pill-card:hover {
        border-color: rgba(139, 92, 246, 0.32);
        transform: translateY(-2px);
    }

    .insight-pill-top {
        display: flex;
        align-items: center;
        gap: 7px;
        margin-bottom: 5px;
    }

    .insight-pill-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--accent);
        box-shadow: 0 0 8px var(--accent);
    }

    .insight-pill-label {
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        color: var(--muted);
    }

    .insight-pill-value {
        font-size: 15px;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .insight-pill-detail {
        margin-top: 3px;
        font-size: 11.5px;
        color: #CBD5E1;
        line-height: 1.45;
    }

    /* --------------------------- Section heads ------------------------- */
    .section-head {
        margin: 24px 0 13px 0;
        animation: fadeSlideUp 0.45s var(--ease) both;
    }

    .section-title-row {
        display: flex;
        align-items: center;
        gap: 9px;
    }

    .section-accent {
        width: 4px;
        height: 18px;
        border-radius: 999px;
        background: linear-gradient(180deg, var(--primary) 0%, var(--secondary) 100%);
        flex: 0 0 auto;
    }

    .section-title {
        font-size: 18px;
        font-weight: 750;
        letter-spacing: -0.015em;
        color: var(--text);
    }

    .section-sub {
        margin-top: 4px;
        margin-left: 13px;
        font-size: 12.5px;
        color: var(--muted);
        line-height: 1.5;
    }

    /* ---------------------------- Bento cards -------------------------- */
    [class*="st-key-bento_"],
    [class*="st-key-model_toolbar_"] {
        background: linear-gradient(180deg, rgba(14, 20, 36, 0.94) 0%, rgba(8, 12, 22, 0.98) 100%) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 18px !important;
        padding: 16px 18px 14px 18px !important;
        box-shadow:
            0 18px 44px rgba(0, 0, 0, 0.46),
            inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
        transition: border-color 0.22s var(--ease), box-shadow 0.22s var(--ease), transform 0.22s var(--ease);
        animation: fadeSlideUp 0.5s var(--ease) both;
    }

    [class*="st-key-bento_"]:hover {
        border-color: rgba(139, 92, 246, 0.36) !important;
        box-shadow:
            0 22px 52px rgba(0, 0, 0, 0.56),
            0 0 28px rgba(139, 92, 246, 0.10) !important;
    }

    [class*="st-key-model_toolbar_"] {
        margin-bottom: 16px !important;
        padding: 13px 18px !important;
    }

    .bento-card-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding-bottom: 10px;
        margin-bottom: 4px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.10);
    }

    .bento-card-title {
        font-size: 14.5px;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .bento-card-tag {
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--tag-color);
        background: var(--tag-bg);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 999px;
        padding: 3px 9px;
        white-space: nowrap;
    }

    .bento-card-foot {
        margin-top: 4px;
        padding-top: 10px;
        border-top: 1px solid rgba(148, 163, 184, 0.09);
        font-size: 11.7px;
        line-height: 1.52;
        color: var(--muted);
    }

    /* Keep Plotly transparent inside Bento cards */
    [class*="st-key-bento_"] [data-testid="stPlotlyChart"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        border-radius: 0 !important;
    }

    [data-testid="stCaptionContainer"] p {
        font-size: 11.8px;
        color: var(--muted);
        line-height: 1.55;
    }

    /* ---------------------- Segmented Controls ------------------------- */
    [data-testid="stBaseButtonGroup"],
    [data-baseweb="button-group"] {
        background: rgba(4, 6, 13, 0.85);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 3px;
        gap: 4px;
    }

    [data-testid="stBaseButtonGroup"] button,
    [data-baseweb="button-group"] button {
        border-radius: 9px !important;
        border: none !important;
        font-size: 12.2px !important;
        font-weight: 600 !important;
        padding: 6px 14px !important;
        transition: all 0.18s var(--ease) !important;
    }

    [data-testid="stBaseButtonGroup"] button[aria-pressed="true"],
    [data-baseweb="button-group"] button[aria-pressed="true"] {
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.88) 0%, rgba(99, 102, 241, 0.88) 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 14px rgba(139, 92, 246, 0.35) !important;
    }

    /* ------------------------------- Forms ----------------------------- */
    [data-testid="stForm"] {
        background: linear-gradient(180deg, rgba(14, 20, 36, 0.94) 0%, rgba(8, 12, 22, 0.98) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 20px;
        padding: 20px 22px 18px 22px;
        box-shadow:
            0 18px 44px rgba(0, 0, 0, 0.48),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        animation: fadeSlideUp 0.45s var(--ease) both;
    }

    .studio-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 10px;
    }

    .studio-title {
        font-size: 15.5px;
        font-weight: 750;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .studio-sub {
        font-size: 11.6px;
        color: var(--muted);
        margin-top: 2px;
    }

    .studio-pill {
        font-size: 10.5px;
        font-weight: 600;
        color: var(--secondary);
        background: rgba(34, 211, 238, 0.12);
        border: 1px solid rgba(34, 211, 238, 0.25);
        border-radius: 999px;
        padding: 4px 10px;
        white-space: nowrap;
    }

    /* Tabs inside studio */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 6px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
        padding-bottom: 6px;
        margin-bottom: 10px;
    }

    [data-testid="stTabs"] [role="tab"] {
        background: rgba(8, 12, 24, 0.55);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 7px 14px;
        font-size: 12.2px;
        font-weight: 600;
        color: var(--muted);
        transition: all 0.18s var(--ease);
    }

    [data-testid="stTabs"] [role="tab"]:hover {
        color: var(--text);
        border-color: rgba(139, 92, 246, 0.40);
    }

    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.22) 0%, rgba(34, 211, 238, 0.10) 100%);
        border-color: rgba(139, 92, 246, 0.50);
        color: #FFFFFF;
    }

    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        display: none;
    }

    .form-section-head {
        margin: 12px 0 8px 0;
        padding-top: 10px;
        border-top: 1px solid rgba(148, 163, 184, 0.10);
    }

    .form-section-head:first-of-type {
        margin-top: 2px;
        padding-top: 0;
        border-top: none;
    }

    .form-section-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 13px;
        font-weight: 700;
        color: var(--text);
    }

    .form-section-title::before {
        content: "";
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
        box-shadow: 0 0 8px rgba(139, 92, 246, 0.55);
        flex: 0 0 auto;
    }

    .form-section-sub {
        margin-top: 2px;
        margin-left: 15px;
        font-size: 11.4px;
        color: var(--muted);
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
        background: linear-gradient(90deg, #8B5CF6 0%, #6366F1 52%, #06B6D4 100%);
        background-size: 160% 100%;
        border: 1px solid rgba(167, 139, 250, 0.45);
        color: #FFFFFF;
        font-weight: 700;
        font-size: 13.6px;
        letter-spacing: 0.01em;
        border-radius: 12px;
        padding: 0.7rem 1.15rem;
        margin-top: 10px;
        box-shadow: 0 10px 26px rgba(139, 92, 246, 0.30);
        transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease), background-position 0.35s var(--ease);
    }

    [data-testid="stFormSubmitButton"] button:hover,
    button[kind="primary"]:hover,
    .stButton button[kind="primary"]:hover {
        background-position: 100% 0;
        border-color: rgba(34, 211, 238, 0.55);
        color: #FFFFFF;
        transform: translateY(-1px);
        box-shadow: 0 14px 32px rgba(139, 92, 246, 0.42);
    }

    .stButton button {
        border-radius: 10px;
        border: 1px solid var(--border-subtle);
        background: var(--card);
        color: var(--text);
        transition: border-color 0.18s var(--ease), transform 0.18s var(--ease);
    }

    /* ----------------------------- Expanders --------------------------- */
    [data-testid="stExpander"] {
        background: rgba(8, 12, 22, 0.94);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        overflow: hidden;
        margin-top: 12px;
    }

    [data-testid="stExpander"] summary {
        color: var(--text);
        font-weight: 600;
        font-size: 12.6px;
    }

    [data-testid="stExpander"] summary:hover {
        color: #FFFFFF;
    }

    /* ---------------------------- Result card -------------------------- */
    .result-card {
        background:
            radial-gradient(460px 220px at 100% 0%, var(--band-soft), transparent 66%),
            linear-gradient(180deg, rgba(14, 20, 36, 0.96) 0%, rgba(7, 10, 19, 0.99) 100%);
        border: 1px solid var(--band);
        border-radius: 20px;
        padding: 22px 22px 18px 22px;
        min-height: 248px;
        margin-bottom: 14px;
        box-shadow:
            0 20px 50px rgba(0, 0, 0, 0.52),
            inset 0 1px 0 rgba(255, 255, 255, 0.06);
        animation: fadeSlideUp 0.4s var(--ease) both;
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
        letter-spacing: 0.13em;
        color: var(--muted);
    }

    .result-band {
        font-size: 9.8px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--band);
        background: var(--band-soft);
        border: 1px solid var(--band);
        border-radius: 999px;
        padding: 4px 9px;
        white-space: nowrap;
    }

    .result-value {
        margin: 16px 0 12px 0;
        font-family: 'JetBrains Mono', 'Plus Jakarta Sans', sans-serif;
        font-size: 50px;
        font-weight: 700;
        line-height: 0.98;
        letter-spacing: -0.04em;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .result-value span {
        margin-left: 5px;
        font-size: 15.5px;
        font-weight: 600;
        letter-spacing: 0;
        color: var(--muted);
    }

    .result-value-class {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: 42px;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--band);
    }

    .score-meter-wrap {
        margin-bottom: 14px;
    }

    .score-scale {
        position: relative;
        height: 15px;
        margin-top: 4px;
        font-family: 'JetBrains Mono', sans-serif;
        font-size: 9.5px;
        color: #64748B;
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
        margin-top: 15px;
        display: flex;
        flex-direction: column;
        gap: 10px;
    }

    .prob-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 11.6px;
        color: #CBD5E1;
        margin-bottom: 5px;
    }

    .prob-name {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-weight: 600;
    }

    .prob-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
        flex: 0 0 auto;
    }

    .prob-head b {
        font-family: 'JetBrains Mono', 'Plus Jakarta Sans', sans-serif;
        color: var(--text);
        font-size: 11.4px;
        font-variant-numeric: tabular-nums;
    }

    .score-meter {
        height: 8px;
        border-radius: 999px;
        background: rgba(4, 6, 13, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.12);
        overflow: hidden;
    }

    .score-meter span {
        display: block;
        height: 100%;
        border-radius: 999px;
        transition: width 0.6s var(--ease);
    }

    .result-range {
        margin-top: 10px;
        font-size: 12px;
        color: #CBD5E1;
    }

    .result-range b { color: var(--text); }
    .result-range span { color: var(--muted); }

    .result-meta {
        margin-top: 15px;
        padding-top: 12px;
        border-top: 1px solid var(--border-subtle);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        font-size: 11px;
        color: var(--muted);
    }

    .result-meta b {
        color: var(--text);
        font-weight: 600;
        text-align: right;
    }

    .result-placeholder {
        border-style: dashed;
        border-color: rgba(139, 92, 246, 0.30);
        background: linear-gradient(180deg, rgba(11, 16, 29, 0.88) 0%, rgba(7, 10, 19, 0.96) 100%);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        min-height: 248px;
    }

    .placeholder-icon-wrap {
        width: 48px;
        height: 48px;
        border-radius: 14px;
        display: grid;
        place-items: center;
        background: rgba(139, 92, 246, 0.16);
        border: 1px solid rgba(139, 92, 246, 0.30);
        color: var(--primary-bright);
        margin-bottom: 12px;
    }

    .placeholder-icon-wrap svg {
        width: 22px;
        height: 22px;
    }

    .placeholder-title {
        font-size: 16.5px;
        font-weight: 750;
        color: var(--text);
        margin-bottom: 6px;
    }

    .placeholder-text {
        font-size: 12px;
        line-height: 1.58;
        color: var(--muted);
        max-width: 280px;
    }

    .placeholder-text b { color: #E2E8F0; }

    /* -------------------------- Tables / panels ------------------------ */
    .panel {
        background: linear-gradient(180deg, rgba(14, 20, 36, 0.94) 0%, rgba(8, 12, 22, 0.98) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 18px;
        padding: 18px 20px 16px 20px;
        box-shadow:
            0 18px 44px rgba(0, 0, 0, 0.46),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        animation: fadeSlideUp 0.5s var(--ease) both;
    }

    .band-guide-panel { margin-top: 2px; }

    .band-guide-list {
        display: flex;
        flex-direction: column;
        gap: 9px;
    }

    .band-guide-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 9px 11px;
        border-radius: 10px;
        background: rgba(4, 6, 13, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.08);
        font-size: 12px;
    }

    .band-guide-name {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-weight: 600;
        color: #E2E8F0;
    }

    .band-guide-range {
        font-family: 'JetBrains Mono', 'Plus Jakarta Sans', sans-serif;
        font-size: 11.2px;
        color: var(--muted);
    }

    .panel-head { margin-bottom: 13px; }
    .panel-title { font-size: 14.4px; font-weight: 700; color: var(--text); letter-spacing: -0.01em; }
    .panel-sub { margin-top: 3px; font-size: 11.3px; color: var(--muted); }
    .panel-foot { margin-top: 12px; font-size: 11.3px; line-height: 1.5; color: var(--muted); }

    .table-wrap { overflow-x: auto; }
    .data-table { width: 100%; border-collapse: collapse; font-size: 12.4px; }

    .data-table th {
        text-align: left;
        padding: 8px 10px;
        color: var(--muted);
        font-size: 9.8px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        border-bottom: 1px solid var(--border-subtle);
        white-space: nowrap;
    }

    .data-table td {
        padding: 11px 10px;
        color: #E2E8F0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }

    .data-table tr:last-child td { border-bottom: none; }

    .data-table tbody tr {
        transition: background 0.16s var(--ease);
    }

    .data-table tbody tr:hover td {
        background: rgba(139, 92, 246, 0.06);
    }

    .data-table tr.best-row td {
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.18) 0%, rgba(34, 211, 238, 0.08) 100%);
        color: var(--text);
        font-weight: 600;
    }

    .data-table tr.best-row td:first-child {
        border-left: 3px solid var(--secondary);
        border-radius: 6px 0 0 6px;
    }

    .data-table tr.best-row td:last-child { border-radius: 0 6px 6px 0; }

    /* --------------------------- Main controls ------------------------- */
    [data-baseweb="select"] > div {
        background: #060912;
        border-color: var(--border-subtle);
        border-radius: 10px;
        transition: border-color 0.18s var(--ease), box-shadow 0.18s var(--ease);
    }

    [data-baseweb="select"] > div:hover {
        border-color: rgba(139, 92, 246, 0.55);
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.12);
    }

    /* Slider track & thumb polish */
    [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
        background: #22D3EE !important;
        border: 2px solid #04060D !important;
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.32) !important;
        transition: transform 0.15s var(--ease), box-shadow 0.15s var(--ease);
    }

    [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"]:hover {
        transform: scale(1.12);
        box-shadow: 0 0 0 5px rgba(34, 211, 238, 0.25) !important;
    }

    /* ----------------------------- Footer ------------------------------ */
    .page-footer {
        margin-top: 26px;
        padding-top: 14px;
        border-top: 1px solid var(--border-subtle);
        font-size: 11.4px;
        color: #64748B;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* ----------------------------- Responsive -------------------------- */
    @media (min-width: 901px) {
        [data-testid="stColumn"]:has(.result-card) {
            position: sticky;
            top: 1.25rem;
            align-self: flex-start;
        }
    }

    @media (max-width: 1100px) {
        h1.page-title { font-size: 27px !important; }
        .kpi-value { font-size: 24px; }
    }

    @media (max-width: 900px) {
        .block-container {
            padding-left: 0.9rem;
            padding-right: 0.9rem;
            padding-top: 1.1rem;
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
            grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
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
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                    <path d="M2 17l10 5 10-5"/>
                    <path d="M2 12l10 5 10-5"/>
                </svg>
            </div>
            <div>
                <div class="brand-title">AI Student Analytics</div>
                <div class="brand-sub">ML Intelligence Suite</div>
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

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    original_columns = df.shape[1] - 2  # exclude derived performance_level / ai_adopter
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-heading">Dataset Snapshot</div>
            <div class="sidebar-note">
                <b>cleaned_dataset.xlsx</b><br>
                {kpis['total_students']:,} students · {original_columns} columns<br>
                {kpis['ai_adopters']:,} AI adopters · {kpis['pass_rate']:.1f}% pass rate
            </div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-heading">Performance Bands</div>
            <div class="sidebar-note">
                <span class="legend-dot" style="background:#F87171"></span>Low &lt; 60<br>
                <span class="legend-dot" style="background:#FBBF24"></span>Average 60–&lt;80<br>
                <span class="legend-dot" style="background:#34D399"></span>High ≥ 80
            </div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-heading">Active Models</div>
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
        "All statistics &amp; metrics computed live.</div>",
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
                <span class="live-dot"></span>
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
