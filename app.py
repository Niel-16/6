from __future__ import annotations

import base64
import inspect
import json
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# =============================================================================
# 1. Konfigurasi Halaman & Sistem Desain ("Obsidian & Brushed Champagne")
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
DATA_PATH = BASE_DIR / "hotel_clean.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
RESULTS_PATH = BASE_DIR / "results.json"
BACKGROUND_PATH = ASSET_DIR / "hotel_lobby_bg.webp"

st.set_page_config(
    page_title="LUXE HOTEL · Reservation Intelligence Studio",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Palet Warna Luxury Hospitality (Zero Streamlit Default Red)
GOLD = "#D4AF6A"
GOLD_BRIGHT = "#ECD29D"
GOLD_DEEP = "#9E7A36"
IVORY = "#F4EFE6"
SLATE_TEXT = "#C2CDD8"
MUTED = "#8FA0B2"
OBSIDIAN = "#0A1018"
SURFACE = "rgba(15, 24, 37, 0.84)"
SURFACE_SOLID = "#101A28"
JADE = "#4FB39D"        # Not_Canceled / Retained
CORAL = "#DF736B"       # Canceled / High Risk
AZURE = "#6D9DC5"       # Volume / Neutral Metric
AMBER = "#E3B35C"       # Moderate Risk
VIOLET = "#9C8ADE"      # Model Comparison Accent

STATUS_COLORS = {"Canceled": CORAL, "Not_Canceled": JADE}
STATUS_DISPLAY = {"Canceled": "Dibatalkan (Canceled)", "Not_Canceled": "Terlaksana (Not Canceled)"}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def _stretch_kwargs(widget_fn: Any) -> dict[str, Any]:
    """Kompatibilitas parameter lebar penuh pada berbagai versi Streamlit."""
    try:
        params = inspect.signature(widget_fn).parameters
        if "width" in params:
            return {"width": "stretch"}
        if "use_container_width" in params:
            return {"use_container_width": True}
    except (TypeError, ValueError):
        pass
    return {}


@st.cache_data(show_spinner=False)
def _background_base64(path_string: str) -> str:
    path = Path(path_string)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def apply_design_system() -> None:
    """Terapkan tata letak arsitektural, tipografi editorial, dan mikro-interaksi CSS 60fps."""
    bg64 = _background_base64(str(BACKGROUND_PATH))
    lobby_layer = (
        f'url("data:image/webp;base64,{bg64}")'
        if bg64
        else "radial-gradient(circle at 20% 20%, #1B2A3E 0%, #0A1018 75%)"
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {{
            --gold: {GOLD};
            --gold-bright: {GOLD_BRIGHT};
            --gold-deep: {GOLD_DEEP};
            --ivory: {IVORY};
            --slate: {SLATE_TEXT};
            --muted: {MUTED};
            --obsidian: {OBSIDIAN};
            --surface: {SURFACE};
            --border-subtle: rgba(212, 175, 106, 0.20);
            --border-hover: rgba(236, 210, 157, 0.56);
        }}

        /* ---------- Base Canvas & Lobby Ambience ---------- */
        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--ivory);
            scroll-behavior: smooth;
        }}

        [data-testid="stAppViewContainer"] {{
            background-image:
                linear-gradient(145deg, rgba(8, 13, 21, 0.86) 0%, rgba(11, 18, 29, 0.76) 48%, rgba(8, 13, 21, 0.89) 100%),
                {lobby_layer};
            background-size: cover;
            background-position: center 32%;
            background-attachment: fixed;
        }}

        [data-testid="stHeader"] {{
            background: rgba(8, 13, 21, 0.35);
            backdrop-filter: blur(10px);
        }}

        [data-testid="stMain"] {{
            background: transparent;
        }}

        .block-container {{
            max-width: 1520px;
            padding-top: 1.15rem;
            padding-bottom: 3rem;
        }}

        /* Custom Scrollbar */
        ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
        ::-webkit-scrollbar-track {{ background: #0A1018; }}
        ::-webkit-scrollbar-thumb {{
            background: rgba(212, 175, 106, 0.32);
            border-radius: 999px;
        }}
        ::-webkit-scrollbar-thumb:hover {{ background: rgba(212, 175, 106, 0.62); }}

        /* ---------- Keyframes ---------- */
        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        /* ---------- Masthead Bar ---------- */
        .luxe-masthead {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            flex-wrap: wrap;
            padding: 6px 4px 14px 4px;
            margin-bottom: 12px;
            border-bottom: 1px solid rgba(212, 175, 106, 0.22);
        }}
        .luxe-brand-wrap {{
            display: flex;
            align-items: baseline;
            gap: 14px;
            flex-wrap: wrap;
        }}
        .luxe-brand-mark {{
            font-family: 'Cormorant Garamond', Georgia, serif;
            font-size: 1.58rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            color: var(--gold-bright);
            line-height: 1;
        }}
        .luxe-brand-tagline {{
            font-size: 0.73rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--muted);
            font-weight: 600;
        }}
        .luxe-meta-strip {{
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }}
        .luxe-meta-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 6px 12px;
            border-radius: 999px;
            background: rgba(16, 26, 40, 0.85);
            border: 1px solid rgba(212, 175, 106, 0.26);
            font-size: 0.72rem;
            color: var(--slate);
            letter-spacing: 0.04em;
        }}
        .luxe-meta-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: {JADE};
            box-shadow: 0 0 10px rgba(79, 179, 157, 0.65);
        }}

        /* ---------- Segmented Top Navigation (Zero Radio Dots!) ---------- */
        div[class*="st-key-main_nav"] {{
            position: sticky;
            top: 0.55rem;
            z-index: 999;
            background: rgba(11, 18, 28, 0.88);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid rgba(212, 175, 106, 0.24);
            border-radius: 14px;
            padding: 6px 8px;
            margin-bottom: 14px;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
        }}
        div[class*="st-key-main_nav"] div[role="radiogroup"] {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            width: 100%;
        }}
        /* Sembunyikan lingkaran radio bawaan browser */
        div[class*="st-key-main_nav"] div[role="radiogroup"] label > div:first-child,
        div[class*="st-key-main_nav"] input[type="radio"] {{
            display: none !important;
        }}
        div[class*="st-key-main_nav"] div[role="radiogroup"] label {{
            flex: 1 1 auto;
            justify-content: center;
            text-align: center;
            margin: 0 !important;
            padding: 9px 16px !important;
            border-radius: 10px !important;
            border: 1px solid transparent !important;
            background: transparent !important;
            color: var(--slate) !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em;
            cursor: pointer;
            transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        div[class*="st-key-main_nav"] div[role="radiogroup"] label:hover {{
            color: var(--ivory) !important;
            background: rgba(212, 175, 106, 0.10) !important;
            border-color: rgba(212, 175, 106, 0.28) !important;
            transform: translateY(-1px);
        }}
        div[class*="st-key-main_nav"] div[role="radiogroup"] label:has(input:checked) {{
            color: #101824 !important;
            background: linear-gradient(135deg, #EAD09B 0%, #C79C4E 100%) !important;
            border-color: rgba(255, 243, 214, 0.75) !important;
            box-shadow: 0 6px 18px rgba(212, 175, 106, 0.28);
        }}
        div[class*="st-key-main_nav"] div[role="radiogroup"] label:has(input:checked) p {{
            color: #101824 !important;
            font-weight: 700 !important;
        }}

        /* ---------- Preset Pills (Radio Horizontal di Control Bar) ---------- */
        div[class*="st-key-preset_selector"] div[role="radiogroup"] {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }}
        div[class*="st-key-preset_selector"] div[role="radiogroup"] label > div:first-child,
        div[class*="st-key-preset_selector"] input[type="radio"] {{
            display: none !important;
        }}
        div[class*="st-key-preset_selector"] div[role="radiogroup"] label {{
            padding: 5px 12px !important;
            border-radius: 999px !important;
            border: 1px solid rgba(212, 175, 106, 0.24) !important;
            background: rgba(17, 27, 41, 0.85) !important;
            font-size: 0.76rem !important;
            font-weight: 500 !important;
            cursor: pointer;
            transition: all 0.2s ease;
        }}
        div[class*="st-key-preset_selector"] div[role="radiogroup"] label:hover {{
            border-color: var(--gold) !important;
            background: rgba(212, 175, 106, 0.14) !important;
        }}
        div[class*="st-key-preset_selector"] div[role="radiogroup"] label:has(input:checked) {{
            background: rgba(212, 175, 106, 0.22) !important;
            border-color: var(--gold-bright) !important;
        }}
        div[class*="st-key-preset_selector"] div[role="radiogroup"] label:has(input:checked) p {{
            color: var(--gold-bright) !important;
            font-weight: 700 !important;
        }}

        /* ---------- Eradicate Streamlit Default Coral-Red Tags & Sliders ---------- */
        span[data-baseweb="tag"] {{
            background: rgba(212, 175, 106, 0.17) !important;
            border: 1px solid rgba(212, 175, 106, 0.52) !important;
            border-radius: 7px !important;
            padding: 2px 7px !important;
        }}
        span[data-baseweb="tag"] span {{
            color: var(--gold-bright) !important;
            font-weight: 600 !important;
            font-size: 0.76rem !important;
        }}
        span[data-baseweb="tag"] svg {{
            fill: var(--gold-bright) !important;
            color: var(--gold-bright) !important;
        }}
        span[data-baseweb="tag"]:hover {{
            background: rgba(212, 175, 106, 0.28) !important;
        }}

        /* Inputs, Selectboxes, Popovers */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > div {{
            background: rgba(14, 23, 36, 0.92) !important;
            border: 1px solid rgba(212, 175, 106, 0.24) !important;
            border-radius: 10px !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"] > div:hover {{
            border-color: rgba(236, 210, 157, 0.65) !important;
            box-shadow: 0 0 0 3px rgba(212, 175, 106, 0.10) !important;
        }}
        div[data-baseweb="popover"],
        div[data-baseweb="menu"],
        ul[role="listbox"] {{
            background: #121E2E !important;
            border: 1px solid rgba(212, 175, 106, 0.34) !important;
            border-radius: 12px !important;
            box-shadow: 0 20px 44px rgba(0, 0, 0, 0.50) !important;
        }}
        li[role="option"] {{
            color: var(--ivory) !important;
            font-size: 0.84rem !important;
        }}
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {{
            background: rgba(212, 175, 106, 0.18) !important;
            color: var(--gold-bright) !important;
        }}

        /* Sliders */
        div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
            background: var(--gold) !important;
        }}
        div[data-testid="stSlider"] [role="slider"] {{
            background: var(--gold-bright) !important;
            border: 2px solid #101824 !important;
            box-shadow: 0 0 0 4px rgba(212, 175, 106, 0.22) !important;
        }}

        /* ---------- Buttons: Primary Brushed Gold vs Secondary Glass ---------- */
        div.stButton > button,
        div[data-testid="stFormSubmitButton"] > button {{
            border: 1px solid rgba(246, 224, 178, 0.68) !important;
            border-radius: 10px !important;
            background: linear-gradient(135deg, #E8CA8F 0%, #C59949 100%) !important;
            color: #101824 !important;
            font-weight: 700 !important;
            font-size: 0.83rem !important;
            letter-spacing: 0.02em;
            min-height: 2.55rem;
            box-shadow: 0 6px 18px rgba(197, 153, 73, 0.22);
            transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        div.stButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 10px 26px rgba(212, 175, 106, 0.34) !important;
            border-color: #FFF2D6 !important;
        }}
        div.stButton > button p,
        div[data-testid="stFormSubmitButton"] > button p {{
            color: #101824 !important;
            font-weight: 700 !important;
        }}

        div.stDownloadButton > button {{
            border: 1px solid rgba(212, 175, 106, 0.42) !important;
            border-radius: 10px !important;
            background: rgba(16, 26, 40, 0.88) !important;
            color: var(--gold-bright) !important;
            font-weight: 600 !important;
            font-size: 0.81rem !important;
            min-height: 2.45rem;
            transition: all 0.22s ease !important;
        }}
        div.stDownloadButton > button:hover {{
            border-color: var(--gold-bright) !important;
            background: rgba(212, 175, 106, 0.16) !important;
            transform: translateY(-1px);
        }}
        div.stDownloadButton > button p {{
            color: var(--gold-bright) !important;
        }}

        /* ---------- Containers, Metrics & Cards with Subtle Specular Hover ---------- */
        div[data-testid="stVerticalBlockBorderWrapper"] > div {{
            background: rgba(13, 21, 33, 0.82) !important;
            backdrop-filter: blur(18px);
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.24);
        }}

        [data-testid="stMetric"] {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(155deg, rgba(20, 31, 47, 0.92), rgba(12, 19, 30, 0.94));
            border: 1px solid var(--border-subtle);
            border-top: 2px solid var(--gold);
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.22);
            animation: fadeSlideUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        }}
        [data-testid="stMetric"]::after {{
            content: "";
            position: absolute;
            inset: -60% -50%;
            background: linear-gradient(115deg, transparent 42%, rgba(236, 210, 157, 0.16) 50%, transparent 58%);
            transform: translateX(-120%);
            transition: transform 0.75s ease;
            pointer-events: none;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-3px);
            border-color: var(--border-hover);
            box-shadow: 0 16px 34px rgba(0, 0, 0, 0.32), 0 0 22px rgba(212, 175, 106, 0.14);
        }}
        [data-testid="stMetric"]:hover::after {{
            transform: translateX(120%);
        }}
        [data-testid="stMetricLabel"] p {{
            color: var(--muted) !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        [data-testid="stMetricValue"] {{
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums;
            color: var(--ivory) !important;
            font-size: 1.72rem !important;
            font-weight: 600 !important;
        }}

        /* Executive Hero (Reserved for Overview) */
        .exec-banner {{
            position: relative;
            overflow: hidden;
            border-radius: 18px;
            border: 1px solid rgba(212, 175, 106, 0.34);
            padding: 26px 30px;
            margin: 12px 0 18px 0;
            background-image:
                linear-gradient(95deg, rgba(8, 13, 21, 0.90) 0%, rgba(11, 18, 29, 0.72) 55%, rgba(11, 18, 29, 0.42) 100%),
                {lobby_layer};
            background-size: cover;
            background-position: center 44%;
            box-shadow: 0 20px 46px rgba(0, 0, 0, 0.34);
            animation: fadeSlideUp 0.5s ease both;
        }}
        .exec-kicker {{
            color: var(--gold-bright);
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }}
        .exec-title {{
            font-family: 'Cormorant Garamond', Georgia, serif;
            font-size: clamp(1.75rem, 2.7vw, 2.45rem);
            font-weight: 700;
            line-height: 1.12;
            color: var(--ivory);
            margin: 0 0 8px 0;
        }}
        .exec-sub {{
            color: var(--slate);
            font-size: 0.91rem;
            line-height: 1.6;
            max-width: 780px;
            margin: 0;
        }}

        /* Compact Sub-Page Header (Keeps Charts Above the Fold) */
        .subpage-header {{
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            flex-wrap: wrap;
            padding: 14px 20px;
            margin: 10px 0 16px 0;
            border-radius: 14px;
            background: rgba(14, 22, 34, 0.84);
            border: 1px solid rgba(212, 175, 106, 0.24);
            border-left: 3px solid var(--gold);
        }}
        .subpage-title {{
            font-size: 1.28rem;
            font-weight: 700;
            color: var(--ivory);
            margin: 2px 0 3px 0;
        }}
        .subpage-desc {{
            font-size: 0.84rem;
            color: var(--slate);
            margin: 0;
        }}

        /* Telemetry Ribbon */
        .telemetry-card {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 9px 14px;
            border-radius: 11px;
            background: rgba(12, 20, 31, 0.82);
            border: 1px solid rgba(212, 175, 106, 0.20);
            font-size: 0.79rem;
            color: var(--muted);
        }}
        .telemetry-card strong {{
            font-family: 'JetBrains Mono', monospace;
            color: var(--gold-bright);
            font-size: 0.88rem;
        }}

        /* Insight Cards */
        .insight-panel {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(150deg, rgba(19, 30, 46, 0.90), rgba(11, 18, 28, 0.92));
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 16px 18px;
            height: 100%;
            transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease;
        }}
        .insight-panel:hover {{
            transform: translateY(-2px);
            border-color: var(--border-hover);
            box-shadow: 0 14px 28px rgba(0, 0, 0, 0.28);
        }}
        .insight-tag {{
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--gold);
            margin-bottom: 6px;
        }}
        .insight-stat {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.26rem;
            font-weight: 600;
            color: var(--ivory);
            margin-bottom: 5px;
        }}
        .insight-body {{
            font-size: 0.81rem;
            color: var(--slate);
            line-height: 1.52;
        }}

        /* Section Dividers & Headings */
        .sec-kicker {{
            color: var(--gold);
            font-size: 0.69rem;
            font-weight: 700;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            margin-bottom: 2px;
        }}
        .sec-title {{
            font-size: 1.24rem;
            font-weight: 700;
            color: var(--ivory);
            margin: 0 0 2px 0;
        }}
        .sec-sub {{
            font-size: 0.83rem;
            color: var(--muted);
            margin: 0 0 12px 0;
        }}
        .hairline-sep {{
            border: 0;
            height: 1px;
            background: linear-gradient(90deg, rgba(212, 175, 106, 0.42), rgba(212, 175, 106, 0.04));
            margin: 18px 0;
        }}

        /* Plotly Chart Frame */
        div[data-testid="stPlotlyChart"] {{
            background: rgba(12, 20, 31, 0.76);
            border: 1px solid rgba(212, 175, 106, 0.18);
            border-radius: 14px;
            padding: 4px;
            transition: border-color 0.24s ease, box-shadow 0.24s ease;
        }}
        div[data-testid="stPlotlyChart"]:hover {{
            border-color: rgba(236, 210, 157, 0.46);
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.26);
        }}

        /* Tabs & Expanders */
        button[data-baseweb="tab"] {{
            color: var(--slate) !important;
            font-weight: 600 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--gold-bright) !important;
        }}
        div[data-baseweb="tab-highlight"] {{
            background-color: var(--gold) !important;
        }}
        div[data-testid="stExpander"] {{
            background: rgba(13, 21, 33, 0.78) !important;
            border: 1px solid rgba(212, 175, 106, 0.22) !important;
            border-radius: 12px !important;
        }}
        [data-testid="stDataFrame"] {{
            border: 1px solid rgba(212, 175, 106, 0.22);
            border-radius: 12px;
            overflow: hidden;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="sec-kicker">{kicker}</div>
        <div class="sec-title">{title}</div>
        <div class="sec-sub">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def render_subpage_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="subpage-header">
            <div>
                <div class="sec-kicker">{kicker}</div>
                <div class="subpage-title">{title}</div>
                <p class="subpage-desc">{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_card(tag: str, stat: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="insight-panel">
            <div class="insight-tag">{tag}</div>
            <div class="insight-stat">{stat}</div>
            <div class="insight-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    """Standarisasi visual grafik Plotly agar selaras dengan palet Obsidian & Champagne."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": IVORY, "size": 12},
        title={"font": {"size": 14.5, "color": IVORY}, "x": 0.02, "xanchor": "left"},
        margin={"l": 18, "r": 18, "t": 54, "b": 24},
        legend={"orientation": "h", "y": 1.11, "x": 0, "font": {"size": 11, "color": SLATE_TEXT}},
        hoverlabel={
            "bgcolor": "#132032",
            "bordercolor": GOLD,
            "font": {"family": "Plus Jakarta Sans, sans-serif", "color": IVORY, "size": 12},
        },
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,0.12)", tickfont={"color": SLATE_TEXT})
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.07)", zeroline=False, tickfont={"color": SLATE_TEXT})
    return fig


def show_chart(fig: go.Figure, height: int = 360) -> None:
    st.plotly_chart(
        style_plotly(fig, height),
        **_stretch_kwargs(st.plotly_chart),
        config={"displayModeBar": "hover", "responsive": True, "displaylogo": False},
    )


# =============================================================================
# 2. Pemuatan Data, Model Terlatih, dan Artefak Evaluasi
# =============================================================================
@st.cache_data(show_spinner="Memuat dataset reservasi hotel...")
def load_dataset(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path.name}")
    data = pd.read_csv(path).copy()
    if "booking_status" not in data.columns:
        raise ValueError("Kolom 'booking_status' tidak ditemukan pada dataset.")
    data["Status"] = data["booking_status"].astype(str)
    data["Status_Label"] = data["Status"].map(STATUS_DISPLAY).fillna(data["Status"])
    data["arrival_period"] = pd.to_datetime(
        dict(year=data["arrival_year"], month=data["arrival_month"], day=data["arrival_date"]),
        errors="coerce",
    )
    data["arrival_month_name"] = data["arrival_month"].map(
        {i + 1: name for i, name in enumerate(MONTH_NAMES)}
    )
    data["arrival_day_name"] = data["arrival_dow"].map(
        {i: name for i, name in enumerate(DAY_NAMES)}
    )
    data["est_booking_revenue"] = data["avg_price_per_room"] * data["total_nights"].clip(lower=1)
    return data


@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def load_model_artifact(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Artefak model tidak ditemukan: {path.name}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact or "features" not in artifact:
        raise ValueError("Struktur model.joblib tidak valid.")
    return artifact


@st.cache_data(show_spinner=False)
def load_eval_results(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"File evaluasi tidak ditemukan: {path.name}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def check_required_files() -> None:
    missing = [p.name for p in [DATA_PATH, MODEL_PATH, RESULTS_PATH] if not p.exists()]
    if missing:
        st.error("File proyek belum lengkap: " + ", ".join(missing))
        st.stop()


check_required_files()
apply_design_system()

try:
    df = load_dataset(str(DATA_PATH))
    artifact = load_model_artifact(str(MODEL_PATH))
    results = load_eval_results(str(RESULTS_PATH))
except Exception as exc:
    st.error(f"Gagal memuat komponen aplikasi: {exc}")
    st.stop()

missing_cols = sorted(set(artifact["features"]) - set(df.columns))
if missing_cols:
    st.error("Dataset kekurangan fitur model: " + ", ".join(missing_cols))
    st.stop()


# =============================================================================
# 3. Masthead, Navigasi Segmented & Control Strip Tersinkronisasi
# =============================================================================
PAGES = [
    "Ringkasan Eksekutif",
    "Perilaku Tamu",
    "Evaluasi Model",
    "Simulator Risiko",
    "Eksplorasi Data",
]

st.markdown(
    f"""
    <div class="luxe-masthead">
        <div class="luxe-brand-wrap">
            <span class="luxe-brand-mark">LUXE HOTEL</span>
            <span class="luxe-brand-tagline">Reservation &amp; Revenue Intelligence</span>
        </div>
        <div class="luxe-meta-strip">
            <span class="luxe-meta-pill"><span class="luxe-meta-dot"></span>Dataset Terverifikasi · {len(df):,} Reservasi</span>
            <span class="luxe-meta-pill">Model Aktif · {results.get("best_model", "Random Forest")} (AUC {results.get("models", {}).get("Random Forest", {}).get("auc", 0.955):.3f})</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

selected_page = st.radio(
    "Navigasi Utama",
    PAGES,
    horizontal=True,
    key="main_nav",
    label_visibility="collapsed",
)

# Inisialisasi Filter Global yang Tersinkronisasi (Tanpa Konflik Status)
years_all = sorted(int(v) for v in df["arrival_year"].dropna().unique())
segments_all = sorted(df["market_segment_type"].dropna().astype(str).unique())
statuses_all = [s for s in ["Not_Canceled", "Canceled"] if s in set(df["Status"].unique())]
lead_min, lead_max = 0, int(df["lead_time"].max())
price_min, price_max = 0.0, float(np.ceil(df["avg_price_per_room"].max()))

PRESETS = [
    "Semua Reservasi",
    "Risiko Tinggi (Lead ≥ 90 Hari)",
    "Segmen Online (OTA)",
    "Hanya Dibatalkan",
    "Reservasi Terlaksana",
]

defaults = {
    "preset_selector": "Semua Reservasi",
    "flt_years": years_all,
    "flt_segments": segments_all,
    "flt_statuses": statuses_all,
    "flt_lead": (lead_min, lead_max),
    "flt_price": (price_min, price_max),
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset_filter() -> None:
    """Sinkronkan seluruh kontrol filter saat pengguna memilih skenario preset."""
    preset = st.session_state["preset_selector"]
    st.session_state["flt_years"] = years_all
    st.session_state["flt_price"] = (price_min, price_max)
    if preset == "Semua Reservasi":
        st.session_state["flt_segments"] = segments_all
        st.session_state["flt_statuses"] = statuses_all
        st.session_state["flt_lead"] = (lead_min, lead_max)
    elif preset == "Risiko Tinggi (Lead ≥ 90 Hari)":
        st.session_state["flt_segments"] = segments_all
        st.session_state["flt_statuses"] = statuses_all
        st.session_state["flt_lead"] = (min(90, lead_max), lead_max)
    elif preset == "Segmen Online (OTA)":
        st.session_state["flt_segments"] = ["Online"] if "Online" in segments_all else segments_all
        st.session_state["flt_statuses"] = statuses_all
        st.session_state["flt_lead"] = (lead_min, lead_max)
    elif preset == "Hanya Dibatalkan":
        st.session_state["flt_segments"] = segments_all
        st.session_state["flt_statuses"] = ["Canceled"]
        st.session_state["flt_lead"] = (lead_min, lead_max)
    elif preset == "Reservasi Terlaksana":
        st.session_state["flt_segments"] = segments_all
        st.session_state["flt_statuses"] = ["Not_Canceled"]
        st.session_state["flt_lead"] = (lead_min, lead_max)


def reset_all_filters() -> None:
    st.session_state["preset_selector"] = "Semua Reservasi"
    apply_preset_filter()


with st.container(border=True):
    top_bar_l, top_bar_r = st.columns([4.4, 1.0])
    with top_bar_l:
        st.radio(
            "Skenario Filter Cepat",
            PRESETS,
            horizontal=True,
            key="preset_selector",
            on_change=apply_preset_filter,
            label_visibility="collapsed",
        )
    with top_bar_r:
        st.button(
            "↺ Reset Filter",
            key="btn_reset_filters",
            on_click=reset_all_filters,
            **_stretch_kwargs(st.button),
        )

    c_yr, c_seg, c_stat = st.columns([1.0, 1.85, 1.35])
    with c_yr:
        sel_years = st.multiselect("Tahun Kedatangan", years_all, key="flt_years")
    with c_seg:
        sel_segments = st.multiselect("Segmen Pasar", segments_all, key="flt_segments")
    with c_stat:
        sel_statuses = st.multiselect(
            "Status Reservasi",
            statuses_all,
            format_func=lambda s: "Dibatalkan" if s == "Canceled" else "Terlaksana",
            key="flt_statuses",
        )

    with st.expander("Filter Lanjutan · Rentang Lead Time & Tarif Kamar (ADR)", expanded=False):
        adv_1, adv_2 = st.columns(2)
        with adv_1:
            sel_lead = st.slider(
                "Rentang Lead Time (hari sebelum check-in)",
                min_value=lead_min,
                max_value=lead_max,
                key="flt_lead",
            )
        with adv_2:
            sel_price = st.slider(
                "Rentang Tarif Kamar / ADR ($ per malam)",
                min_value=price_min,
                max_value=price_max,
                step=5.0,
                key="flt_price",
            )

    sel_lead = st.session_state["flt_lead"]
    sel_price = st.session_state["flt_price"]

# Terapkan filter secara konsisten
filtered = df[
    df["arrival_year"].isin(sel_years)
    & df["market_segment_type"].isin(sel_segments)
    & df["Status"].isin(sel_statuses)
    & df["lead_time"].between(sel_lead[0], sel_lead[1])
    & df["avg_price_per_room"].between(sel_price[0], sel_price[1])
].copy()

# Telemetry Strip Ringkas
n_filtered = len(filtered)
n_canceled_flt = int((filtered["Status"] == "Canceled").sum())
rate_flt = n_canceled_flt / n_filtered if n_filtered else 0.0
rev_at_risk = float(filtered.loc[filtered["Status"] == "Canceled", "est_booking_revenue"].sum()) if n_filtered else 0.0

t1, t2, t3, t4, t5 = st.columns([1.15, 1.15, 1.25, 1.45, 1.05])
t1.markdown(f'<div class="telemetry-card"><span>Reservasi Aktif</span><strong>{n_filtered:,}</strong></div>', unsafe_allow_html=True)
t2.markdown(f'<div class="telemetry-card"><span>Cakupan Data</span><strong>{n_filtered / max(len(df), 1):.1%}</strong></div>', unsafe_allow_html=True)
t3.markdown(f'<div class="telemetry-card"><span>Rasio Batal</span><strong>{rate_flt:.1%}</strong></div>', unsafe_allow_html=True)
t4.markdown(f'<div class="telemetry-card"><span>Eksposur Nilai Batal</span><strong>${rev_at_risk:,.0f}</strong></div>', unsafe_allow_html=True)
t5.download_button(
    "↓ Unduh CSV",
    filtered.to_csv(index=False).encode("utf-8"),
    file_name="luxe_hotel_filtered_view.csv",
    mime="text/csv",
    disabled=filtered.empty,
    **_stretch_kwargs(st.download_button),
)

if filtered.empty and selected_page in ["Ringkasan Eksekutif", "Perilaku Tamu", "Eksplorasi Data"]:
    st.warning("Tidak ada data reservasi yang cocok dengan kombinasi filter saat ini. Klik **Reset Filter** di atas untuk memulihkan tampilan.")
    st.stop()


# =============================================================================
# 4. HALAMAN 1: RINGKASAN EKSEKUTIF (EXECUTIVE OVERVIEW)
# =============================================================================
if selected_page == "Ringkasan Eksekutif":
    st.markdown(
        """
        <div class="exec-banner">
            <div class="exec-kicker">EXECUTIVE HOSPITALITY INTELLIGENCE · JULI 2017 – DESEMBER 2018</div>
            <div class="exec-title">Kendali Okupansi &amp; Mitigasi Risiko Pembatalan</div>
            <p class="exec-sub">
                Pemantauan terpadu terhadap 36.238 reservasi hotel untuk memetakan dinamika permintaan bulanan,
                sensitivitas lead time, kontribusi segmen pasar, dan potensi pendapatan yang terdampak pembatalan.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Baseline dataset keseluruhan untuk delta perbandingan
    base_cancel_rate = (df["Status"] == "Canceled").mean()
    base_lead = df["lead_time"].mean()
    base_price = df["avg_price_per_room"].mean()

    cur_canceled = int((filtered["Status"] == "Canceled").sum())
    cur_retained = int((filtered["Status"] == "Not_Canceled").sum())
    cur_cancel_rate = cur_canceled / len(filtered)
    cur_lead = filtered["lead_time"].mean()
    cur_price = filtered["avg_price_per_room"].mean()
    cur_nights = filtered["total_nights"].mean()

    delta_rate_pp = (cur_cancel_rate - base_cancel_rate) * 100
    delta_lead = cur_lead - base_lead
    delta_price = cur_price - base_price

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Reservasi",
        f"{len(filtered):,}",
        f"{len(filtered) / len(df):.1%} dari total dataset",
    )
    k2.metric(
        "Tingkat Pembatalan",
        f"{cur_cancel_rate:.1%}",
        f"{delta_rate_pp:+.1f} pp vs baseline ({base_cancel_rate:.1%})",
        delta_color="inverse",
    )
    k3.metric(
        "Rata-Rata Lead Time",
        f"{cur_lead:.0f} hari",
        f"{delta_lead:+.0f} hari vs baseline",
        delta_color="inverse",
    )
    k4.metric(
        "Tarif Kamar Rata-Rata (ADR)",
        f"${cur_price:,.2f}",
        f"{delta_price:+.2f} vs baseline",
    )

    st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
    render_section_header(
        "DINAMIKA RESERVASI",
        "Trajektori Volume Booking & Rasio Pembatalan",
        "Perbandingan bulanan antara total volume reservasi masuk dan persentase pembatalan.",
    )

    col_trend, col_mix = st.columns([1.68, 1.0])
    with col_trend:
        valid_dates = filtered.dropna(subset=["arrival_period"])
        monthly = (
            valid_dates.groupby(valid_dates["arrival_period"].dt.to_period("M"))
            .agg(
                bookings=("Status", "size"),
                canceled=("Status", lambda s: (s == "Canceled").sum()),
                revenue=("est_booking_revenue", "sum"),
            )
            .reset_index()
        )
        if not monthly.empty:
            monthly["period"] = monthly["arrival_period"].astype(str)
            monthly["cancel_rate"] = monthly["canceled"] / monthly["bookings"]
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=monthly["period"],
                    y=monthly["bookings"],
                    name="Total Reservasi",
                    marker_color="rgba(109, 157, 197, 0.36)",
                    marker_line_color=AZURE,
                    marker_line_width=1,
                    yaxis="y1",
                    hovertemplate="<b>%{x}</b><br>Total Reservasi: %{y:,}<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=monthly["period"],
                    y=monthly["cancel_rate"],
                    name="Rasio Pembatalan",
                    mode="lines+markers",
                    line={"color": GOLD_BRIGHT, "width": 2.8, "shape": "spline"},
                    marker={"size": 7, "color": GOLD, "line": {"color": OBSIDIAN, "width": 1.5}},
                    yaxis="y2",
                    hovertemplate="<b>%{x}</b><br>Rasio Batal: %{y:.1%}<extra></extra>",
                )
            )
            fig.update_layout(
                title="Volume Reservasi vs Tingkat Pembatalan per Bulan",
                yaxis={"title": "Jumlah Reservasi", "gridcolor": "rgba(255,255,255,0.07)"},
                yaxis2={
                    "title": "Rasio Pembatalan",
                    "overlaying": "y",
                    "side": "right",
                    "tickformat": ".0%",
                    "showgrid": False,
                    "range": [0, max(0.6, float(monthly["cancel_rate"].max()) * 1.18)],
                },
            )
            show_chart(fig, 385)
        else:
            st.info("Data tanggal kedatangan tidak tersedia untuk filter aktif.")

    with col_mix:
        status_df = pd.DataFrame(
            {
                "Status": ["Terlaksana", "Dibatalkan"],
                "Jumlah": [cur_retained, cur_canceled],
            }
        )
        fig = px.pie(
            status_df,
            names="Status",
            values="Jumlah",
            hole=0.72,
            color="Status",
            color_discrete_map={"Dibatalkan": CORAL, "Terlaksana": JADE},
            title="Komposisi Status Reservasi",
        )
        fig.update_traces(
            textposition="outside",
            textinfo="percent+label",
            marker={"line": {"color": SURFACE_SOLID, "width": 3}},
            hovertemplate="<b>%{label}</b><br>Jumlah: %{value:,} (%{percent})<extra></extra>",
        )
        fig.add_annotation(
            text=f"<b>{cur_cancel_rate:.1%}</b><br><span style='font-size:11px;color:#8FA0B2'>Rasio Batal</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 19, "color": IVORY},
        )
        fig.update_layout(showlegend=False)
        show_chart(fig, 385)

    c_seg, c_lead = st.columns(2)
    with c_seg:
        seg = (
            filtered.groupby("market_segment_type")
            .agg(
                bookings=("Status", "size"),
                canceled=("Status", lambda s: (s == "Canceled").sum()),
            )
            .reset_index()
        )
        seg["cancel_rate"] = seg["canceled"] / seg["bookings"]
        seg = seg.sort_values("cancel_rate", ascending=True)
        fig = px.bar(
            seg,
            x="cancel_rate",
            y="market_segment_type",
            orientation="h",
            text=seg.apply(lambda r: f"{r['cancel_rate']:.1%} ({int(r['bookings']):,})", axis=1),
            title="Tingkat Pembatalan per Segmen Pasar",
            color="cancel_rate",
            color_continuous_scale=[JADE, GOLD, CORAL],
            labels={"cancel_rate": "Rasio Pembatalan", "market_segment_type": "Segmen Pasar"},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(tickformat=".0%", range=[0, max(0.48, float(seg["cancel_rate"].max()) * 1.25)])
        fig.update_coloraxes(showscale=False)
        show_chart(fig, 340)

    with c_lead:
        lead_summary = (
            filtered.groupby("Status")
            .agg(
                median_lead=("lead_time", "median"),
                mean_lead=("lead_time", "mean"),
                count=("Status", "size"),
            )
            .reset_index()
        )
        lead_summary["Label"] = lead_summary["Status"].map({"Canceled": "Dibatalkan", "Not_Canceled": "Terlaksana"})
        fig = px.bar(
            lead_summary,
            x="Label",
            y="median_lead",
            color="Label",
            color_discrete_map={"Dibatalkan": CORAL, "Terlaksana": JADE},
            text=lead_summary["median_lead"].map(lambda v: f"{v:.0f} hari"),
            title="Median Lead Time: Terlaksana vs Dibatalkan",
            labels={"median_lead": "Median Lead Time (hari)", "Label": "Status Reservasi"},
        )
        fig.update_traces(textposition="outside", width=0.46)
        fig.update_yaxes(range=[0, max(140, float(lead_summary["median_lead"].max()) * 1.25)])
        fig.update_layout(showlegend=False)
        show_chart(fig, 340)

    # 3 Kartu Temuan Analitik Dinamis
    st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
    render_section_header(
        "RINGKASAN ANALITIK OTOMATIS",
        "Temuan Utama pada Subset Aktif",
        "Dihitung langsung dari baris data yang lolos filter aktif.",
    )
    top_seg = seg.sort_values("cancel_rate", ascending=False).iloc[0]
    med_cancel = filtered.loc[filtered["Status"] == "Canceled", "lead_time"].median()
    med_retain = filtered.loc[filtered["Status"] == "Not_Canceled", "lead_time"].median()
    gap_text = (
        f"{med_cancel - med_retain:+.0f} hari lebih awal"
        if pd.notna(med_cancel) and pd.notna(med_retain)
        else "N/A"
    )
    req_0_rate = filtered.loc[filtered["no_of_special_requests"] == 0, "Status"].eq("Canceled").mean()
    req_pos_rate = filtered.loc[filtered["no_of_special_requests"] > 0, "Status"].eq("Canceled").mean()

    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        render_insight_card(
            "Segmen Paling Rentan",
            f"{top_seg['market_segment_type']} ({top_seg['cancel_rate']:.1%})",
            f"Tercatat {int(top_seg['canceled']):,} pembatalan dari {int(top_seg['bookings']):,} reservasi pada segmen ini, dengan rata-rata lama inap {cur_nights:.1f} malam.",
        )
    with ic2:
        render_insight_card(
            "Efek Jendela Pemesanan",
            gap_text,
            f"Median lead time reservasi batal adalah {med_cancel:.0f} hari dibanding {med_retain:.0f} hari pada reservasi terlaksana."
            if pd.notna(med_cancel) and pd.notna(med_retain)
            else "Salah satu status reservasi tidak termasuk dalam filter saat ini.",
        )
    with ic3:
        render_insight_card(
            "Dampak Permintaan Khusus",
            f"{req_0_rate:.1%} → {req_pos_rate:.1%}" if pd.notna(req_0_rate) and pd.notna(req_pos_rate) else "N/A",
            "Tamu tanpa permintaan khusus membatalkan jauh lebih sering dibanding tamu yang mengajukan minimal 1 permintaan khusus.",
        )


# =============================================================================
# 5. HALAMAN 2: PERILAKU TAMU (BOOKING & GUEST INSIGHTS)
# =============================================================================
elif selected_page == "Perilaku Tamu":
    render_subpage_header(
        "EKSPLORASI PERILAKU TAMU & SEGMEN",
        "Faktor Penentu Pembatalan Reservasi Hotel",
        "Bandingkan tingkat pembatalan lintas dimensi kamar, paket makan, horizon lead time, tarif kamar (ADR), dan musiman.",
    )

    dim_labels = {
        "room_type_reserved": "Tipe Kamar Dipesan (Room Type)",
        "type_of_meal_plan": "Paket Makan (Meal Plan)",
        "market_segment_type": "Segmen Pasar (Market Segment)",
        "no_of_special_requests": "Jumlah Permintaan Khusus (Special Requests)",
        "repeated_guest": "Status Tamu Loyal (0 = Baru, 1 = Repeat)",
        "required_car_parking_space": "Kebutuhan Parkir (0 = Tidak, 1 = Ya)",
        "arrival_day_name": "Hari Kedatangan (Day of Week)",
    }

    sel_dim = st.selectbox(
        "Pilih Dimensi Analisis",
        list(dim_labels.keys()),
        format_func=lambda k: dim_labels[k],
    )

    breakdown = (
        filtered.groupby(sel_dim, dropna=False)
        .agg(
            bookings=("Status", "size"),
            canceled=("Status", lambda s: (s == "Canceled").sum()),
            avg_price=("avg_price_per_room", "mean"),
            median_lead=("lead_time", "median"),
        )
        .reset_index()
    )
    breakdown["cancel_rate"] = breakdown["canceled"] / breakdown["bookings"]
    breakdown["category"] = breakdown[sel_dim].astype(str)

    if sel_dim == "arrival_day_name":
        order_map = {name: idx for idx, name in enumerate(DAY_NAMES)}
        breakdown["sort_order"] = breakdown["category"].map(order_map).fillna(99)
        breakdown = breakdown.sort_values("sort_order")

    col_b1, col_b2 = st.columns([1.2, 1.0])
    with col_b1:
        plot_df = breakdown if sel_dim == "arrival_day_name" else breakdown.sort_values("cancel_rate", ascending=True)
        fig = px.bar(
            plot_df,
            x="cancel_rate",
            y="category",
            orientation="h",
            color="cancel_rate",
            color_continuous_scale=[JADE, GOLD, CORAL],
            text=plot_df["cancel_rate"].map(lambda v: f"{v:.1%}"),
            title=f"Rasio Pembatalan berdasarkan {dim_labels[sel_dim].split(' (')[0]}",
            labels={"cancel_rate": "Rasio Pembatalan", "category": "Kategori"},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(tickformat=".0%", range=[0, max(0.45, float(plot_df["cancel_rate"].max()) * 1.22)])
        fig.update_coloraxes(showscale=False)
        show_chart(fig, 380)

    with col_b2:
        vol_df = breakdown if sel_dim == "arrival_day_name" else breakdown.sort_values("bookings", ascending=False)
        fig = px.bar(
            vol_df,
            x="category",
            y="bookings",
            color="avg_price",
            color_continuous_scale=[[0, AZURE], [0.5, GOLD], [1, CORAL]],
            title="Volume Reservasi & Rata-Rata ADR ($)",
            labels={"category": "Kategori", "bookings": "Jumlah Reservasi", "avg_price": "ADR ($)"},
        )
        fig.update_layout(xaxis_tickangle=-22)
        show_chart(fig, 380)

    # Kurva Risiko Horizon Lead Time (Sangat Bermanfaat untuk Revenue Manager)
    st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
    render_section_header(
        "HORIZON PEMESANAN",
        "Kurva Risiko Berdasarkan Jendela Lead Time",
        "Semakin jauh jarak waktu pemesanan sebelum tanggal check-in, semakin tinggi probabilitas pembatalan.",
    )

    bins = [-1, 7, 30, 90, 180, 300, 1000]
    bin_labels = [
        "0–7 hari (Last Minute)",
        "8–30 hari (1 Bulan)",
        "31–90 hari (1–3 Bulan)",
        "91–180 hari (3–6 Bulan)",
        "181–300 hari (6–10 Bulan)",
        "> 300 hari (> 10 Bulan)",
    ]
    lt_df = filtered.copy()
    lt_df["lead_window"] = pd.cut(lt_df["lead_time"], bins=bins, labels=bin_labels)
    lt_agg = (
        lt_df.groupby("lead_window", observed=False)
        .agg(
            bookings=("Status", "size"),
            canceled=("Status", lambda s: (s == "Canceled").sum()),
            avg_adr=("avg_price_per_room", "mean"),
        )
        .reset_index()
    )
    lt_agg = lt_agg[lt_agg["bookings"] > 0].copy()
    lt_agg["cancel_rate"] = lt_agg["canceled"] / lt_agg["bookings"]

    fig_lt = go.Figure()
    fig_lt.add_trace(
        go.Bar(
            x=lt_agg["lead_window"].astype(str),
            y=lt_agg["bookings"],
            name="Volume Reservasi",
            marker_color="rgba(109, 157, 197, 0.38)",
            marker_line_color=AZURE,
            marker_line_width=1,
            yaxis="y1",
        )
    )
    fig_lt.add_trace(
        go.Scatter(
            x=lt_agg["lead_window"].astype(str),
            y=lt_agg["cancel_rate"],
            name="Rasio Pembatalan",
            mode="lines+markers+text",
            text=lt_agg["cancel_rate"].map(lambda v: f"{v:.1%}"),
            textposition="top center",
            line={"color": CORAL, "width": 3},
            marker={"size": 9, "color": CORAL, "line": {"color": IVORY, "width": 1.5}},
            yaxis="y2",
        )
    )
    fig_lt.update_layout(
        title="Volume Booking & Lonjakan Rasio Pembatalan Lintas Jendela Lead Time",
        yaxis={"title": "Jumlah Reservasi"},
        yaxis2={
            "title": "Rasio Pembatalan",
            "overlaying": "y",
            "side": "right",
            "tickformat": ".0%",
            "showgrid": False,
            "range": [0, min(1.05, max(0.5, float(lt_agg["cancel_rate"].max()) * 1.22))],
        },
    )
    show_chart(fig_lt, 360)

    c_box, c_heat = st.columns([1.0, 1.35])
    with c_box:
        fig = px.box(
            filtered,
            x="Status_Label",
            y="avg_price_per_room",
            color="Status",
            color_discrete_map=STATUS_COLORS,
            points="outliers",
            title="Sebaran Tarif Kamar (ADR) per Status",
            labels={"avg_price_per_room": "Tarif Kamar / ADR ($)", "Status_Label": "Status"},
        )
        fig.update_layout(showlegend=False)
        show_chart(fig, 380)

    with c_heat:
        heat = filtered.pivot_table(
            index="arrival_month",
            columns="market_segment_type",
            values="Status",
            aggfunc=lambda s: (s == "Canceled").mean(),
        )
        if not heat.empty:
            heat.index = [MONTH_NAMES[int(i) - 1] for i in heat.index]
            fig = px.imshow(
                heat,
                text_auto=".0%",
                aspect="auto",
                color_continuous_scale=[[0.0, "#1E4D4B"], [0.45, GOLD], [1.0, "#C4554E"]],
                labels={"color": "Rasio Batal", "x": "Segmen Pasar", "y": "Bulan Kedatangan"},
                title="Peta Panas Musiman · Bulan Kedatangan × Segmen Pasar",
            )
            show_chart(fig, 380)

    with st.expander("Lihat Tabel Ringkasan Dimensi Terpilih", expanded=False):
        st.dataframe(
            breakdown[["category", "bookings", "canceled", "cancel_rate", "avg_price", "median_lead"]]
            .rename(
                columns={
                    "category": "Kategori",
                    "bookings": "Total Reservasi",
                    "canceled": "Dibatalkan",
                    "cancel_rate": "Rasio Pembatalan",
                    "avg_price": "Rata-Rata ADR ($)",
                    "median_lead": "Median Lead Time (hari)",
                }
            )
            .style.format(
                {
                    "Total Reservasi": "{:,}",
                    "Dibatalkan": "{:,}",
                    "Rasio Pembatalan": "{:.1%}",
                    "Rata-Rata ADR ($)": "${:,.2f}",
                    "Median Lead Time (hari)": "{:.0f}",
                }
            ),
            **_stretch_kwargs(st.dataframe),
            hide_index=True,
        )


# =============================================================================
# 6. HALAMAN 3: EVALUASI MODEL (MODEL PERFORMANCE LAB)
# =============================================================================
elif selected_page == "Evaluasi Model":
    render_subpage_header(
        "LABORATORIUM EVALUASI MODEL KLASIFIKASI",
        "Benchmark Algoritma, Feature Importance & Kalibrasi Threshold",
        "Evaluasi dilakukan pada 20% data uji terstratifikasi (7.248 reservasi) setelah penyetelan hyperparameter 3-fold cross-validation.",
    )

    models = results.get("models", {})
    if not models:
        st.warning("Data evaluasi model tidak ditemukan di results.json.")
    else:
        rows = []
        for name, m in models.items():
            rows.append(
                {
                    "Model": name,
                    "Accuracy": m.get("accuracy", np.nan),
                    "Precision": m.get("precision", np.nan),
                    "Recall": m.get("recall", np.nan),
                    "F1-Score": m.get("f1", np.nan),
                    "ROC-AUC": m.get("auc", np.nan),
                    "MCC": m.get("mcc", np.nan),
                    "CV F1 (Tuned)": m.get("cv_f1_tuned", np.nan),
                }
            )
        metrics_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
        best_name = results.get("best_model", metrics_df.iloc[0]["Model"])
        best = models.get(best_name, {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Terpilih", best_name, f"CV F1: {best.get('cv_f1_tuned', 0):.3f}")
        m2.metric("Akurasi Data Uji", f"{best.get('accuracy', 0):.1%}", f"MCC: {best.get('mcc', 0):.3f}")
        m3.metric("F1-Score (Test)", f"{best.get('f1', 0):.3f}", f"Precision {best.get('precision', 0):.1%} · Recall {best.get('recall', 0):.1%}")
        m4.metric("ROC-AUC Score", f"{best.get('auc', 0):.3f}", "Diskriminasi kelas sangat tinggi")

        col_cmp, col_cm = st.columns([1.2, 1.0])
        with col_cmp:
            long_m = metrics_df.melt(
                id_vars="Model",
                value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                var_name="Metrik",
                value_name="Skor",
            )
            fig = px.bar(
                long_m,
                x="Metrik",
                y="Skor",
                color="Model",
                barmode="group",
                color_discrete_map={"Random Forest": GOLD, "XGBoost": JADE, "Logistic Regression": AZURE},
                title="Perbandingan Kinerja 3 Model Klasifikasi (Test Set)",
            )
            fig.update_yaxes(range=[0.5, 1.02], tickformat=".0%")
            show_chart(fig, 385)

        with col_cm:
            cm = np.asarray(best.get("cm", [[0, 0], [0, 0]]), dtype=int)
            fig = px.imshow(
                cm,
                text_auto=True,
                aspect="auto",
                color_continuous_scale=[[0.0, "#152334"], [0.5, "#3E6B6B"], [1.0, GOLD]],
                labels={"x": "Prediksi Model", "y": "Status Aktual", "color": "Jumlah"},
                x=["Terlaksana (0)", "Dibatalkan (1)"],
                y=["Terlaksana (0)", "Dibatalkan (1)"],
                title=f"Confusion Matrix · {best_name} (n = {cm.sum():,})",
            )
            fig.update_traces(textfont={"size": 16})
            show_chart(fig, 385)

        # Dekomposisi Operasional Confusion Matrix
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        cm1, cm2, cm3, cm4 = st.columns(4)
        with cm1:
            render_insight_card("True Negative (TN)", f"{tn:,}", "Reservasi terlaksana yang diprediksi aman secara tepat.")
        with cm2:
            render_insight_card("True Positive (TP)", f"{tp:,}", "Pembatalan yang berhasil dideteksi lebih awal oleh model.")
        with cm3:
            render_insight_card("False Positive (FP)", f"{fp:,}", "Reservasi aman yang ditandai berisiko (alarm tindak lanjut).")
        with cm4:
            render_insight_card("False Negative (FN)", f"{fn:,}", "Pembatalan yang lolos dari deteksi pada ambang 0,50.")

        st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
        col_fi, col_th = st.columns(2)
        with col_fi:
            imp = pd.Series(results.get("best_importance", {}), dtype=float).sort_values().tail(12)
            if not imp.empty:
                fig = px.bar(
                    x=imp.values,
                    y=imp.index,
                    orientation="h",
                    text= [f"{v:.1%}" for v in imp.values],
                    color=imp.values,
                    color_continuous_scale=[[0, AZURE], [0.5, GOLD], [1, CORAL]],
                    title="Top 12 Kontribusi Fitur (Feature Importance)",
                    labels={"x": "Bobot Kepentingan Relatif", "y": "Fitur"},
                )
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_xaxes(tickformat=".0%", range=[0, float(imp.max()) * 1.2])
                fig.update_coloraxes(showscale=False)
                show_chart(fig, 420)

        with col_th:
            th_df = pd.DataFrame(results.get("threshold", []))
            if not th_df.empty:
                avail_t = th_df["t"].astype(float).tolist()
                chosen_t = st.select_slider(
                    "Simulasi Titik Operasi Threshold Klasifikasi",
                    options=avail_t,
                    value=min(avail_t, key=lambda x: abs(x - 0.50)),
                    format_func=lambda x: f"{x:.2f}",
                )
                th_long = th_df.melt(id_vars="t", value_vars=["precision", "recall", "f1"], var_name="Metrik", value_name="Skor")
                th_long["Metrik"] = th_long["Metrik"].map({"precision": "Precision", "recall": "Recall", "f1": "F1-Score"})
                fig = px.line(
                    th_long,
                    x="t",
                    y="Skor",
                    color="Metrik",
                    markers=True,
                    color_discrete_map={"Precision": GOLD_BRIGHT, "Recall": CORAL, "F1-Score": JADE},
                    title="Trade-Off Precision, Recall & F1-Score",
                    labels={"t": "Threshold Keputusan", "Skor": "Skor Metrik"},
                )
                fig.add_vline(x=chosen_t, line_dash="dash", line_color=GOLD, annotation_text=f"t = {chosen_t:.2f}")
                fig.update_yaxes(range=[0.55, 1.02], tickformat=".0%")
                show_chart(fig, 345)

                sel_row = th_df.loc[(th_df["t"].astype(float) - chosen_t).abs().idxmin()]
                tc1, tc2, tc3 = st.columns(3)
                tc1.metric("Precision", f"{sel_row['precision']:.1%}")
                tc2.metric("Recall", f"{sel_row['recall']:.1%}")
                tc3.metric("F1-Score", f"{sel_row['f1']:.1%}")

        with st.expander("Tabel Lengkap Metrik Evaluasi Semua Model", expanded=False):
            st.dataframe(metrics_df.set_index("Model").style.format("{:.4f}"), **_stretch_kwargs(st.dataframe))


# =============================================================================
# 7. HALAMAN 4: SIMULATOR RISIKO (PREDICTION & DECISION STUDIO)
# =============================================================================
def build_feature_row(values: dict[str, Any], features: list[str]) -> pd.DataFrame:
    row = pd.DataFrame([values])
    missing = [col for col in features if col not in row.columns]
    if missing:
        raise ValueError("Fitur prediksi belum lengkap: " + ", ".join(missing))
    return row.loc[:, features]


def predict_cancel_proba(model: Any, x: pd.DataFrame) -> float:
    probs = model.predict_proba(x)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("Model tidak mengembalikan probabilitas dua kelas.")
    return float(probs[0, 1])


def prepare_batch_features(uploaded: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    data = uploaded.copy()
    if "total_nights" not in data and {"no_of_weekend_nights", "no_of_week_nights"}.issubset(data.columns):
        data["total_nights"] = data["no_of_weekend_nights"] + data["no_of_week_nights"]
    if "total_guests" not in data and {"no_of_adults", "no_of_children"}.issubset(data.columns):
        data["total_guests"] = data["no_of_adults"] + data["no_of_children"]
    if "price_per_person" not in data and {"avg_price_per_room", "total_guests"}.issubset(data.columns):
        data["price_per_person"] = data["avg_price_per_room"] / data["total_guests"].clip(lower=1)
    if "arrival_dow" not in data and {"arrival_year", "arrival_month", "arrival_date"}.issubset(data.columns):
        dt = pd.to_datetime(
            dict(year=data["arrival_year"], month=data["arrival_month"], day=data["arrival_date"]),
            errors="coerce",
        )
        data["arrival_dow"] = dt.dt.weekday
    missing = [col for col in features if col not in data.columns]
    if missing:
        return data, missing
    return data.loc[:, features].copy(), []


if selected_page == "Simulator Risiko":
    render_subpage_header(
        "STUDIO PREDIKSI & SIMULASI KEPUTUSAN",
        "Estimasi Probabilitas Pembatalan Reservasi",
        "Uji skenario tamu secara individual lengkap dengan kurva sensitivitas What-If, atau lakukan batch scoring melalui unggahan file CSV.",
    )

    tab_single, tab_batch = st.tabs(["Simulasi Reservasi Tunggal", "Batch Scoring (Unggah CSV)"])

    with tab_single:
        valid_arrival = df["arrival_period"].dropna()
        min_arr = valid_arrival.min().date() if not valid_arrival.empty else date(2017, 7, 1)
        max_arr = valid_arrival.max().date() if not valid_arrival.empty else date(2018, 12, 31)
        def_arr = date(2018, 7, 15) if min_arr <= date(2018, 7, 15) <= max_arr else min_arr

        meal_opts = sorted(df["type_of_meal_plan"].dropna().astype(str).unique())
        room_opts = sorted(df["room_type_reserved"].dropna().astype(str).unique())
        seg_opts = sorted(df["market_segment_type"].dropna().astype(str).unique())

        sim_defaults = {
            "sim_adults": 2,
            "sim_children": 0,
            "sim_wknd": 1,
            "sim_week": 2,
            "sim_lead": 60,
            "sim_arrival": def_arr,
            "sim_meal": "Meal Plan 1" if "Meal Plan 1" in meal_opts else meal_opts[0],
            "sim_room": "Room_Type 1" if "Room_Type 1" in room_opts else room_opts[0],
            "sim_seg": "Online" if "Online" in seg_opts else seg_opts[0],
            "sim_price": 105.0,
            "sim_parking": False,
            "sim_repeat": False,
            "sim_prev_cancel": 0,
            "sim_prev_ok": 0,
            "sim_requests": 0,
        }
        for k, v in sim_defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        def load_sim_preset(mode: str) -> None:
            if mode == "high_risk":
                st.session_state.update(
                    {
                        "sim_adults": 2,
                        "sim_children": 0,
                        "sim_wknd": 2,
                        "sim_week": 3,
                        "sim_lead": 195,
                        "sim_meal": "Meal Plan 1" if "Meal Plan 1" in meal_opts else meal_opts[0],
                        "sim_room": "Room_Type 1" if "Room_Type 1" in room_opts else room_opts[0],
                        "sim_seg": "Online" if "Online" in seg_opts else seg_opts[0],
                        "sim_price": 135.0,
                        "sim_parking": False,
                        "sim_repeat": False,
                        "sim_prev_cancel": 1,
                        "sim_prev_ok": 0,
                        "sim_requests": 0,
                    }
                )
            elif mode == "corporate_safe":
                st.session_state.update(
                    {
                        "sim_adults": 1,
                        "sim_children": 0,
                        "sim_wknd": 0,
                        "sim_week": 2,
                        "sim_lead": 5,
                        "sim_meal": "Meal Plan 1" if "Meal Plan 1" in meal_opts else meal_opts[0],
                        "sim_room": "Room_Type 1" if "Room_Type 1" in room_opts else room_opts[0],
                        "sim_seg": "Corporate" if "Corporate" in seg_opts else seg_opts[0],
                        "sim_price": 88.0,
                        "sim_parking": True,
                        "sim_repeat": True,
                        "sim_prev_cancel": 0,
                        "sim_prev_ok": 4,
                        "sim_requests": 1,
                    }
                )
            elif mode == "family_requests":
                st.session_state.update(
                    {
                        "sim_adults": 2,
                        "sim_children": 2,
                        "sim_wknd": 2,
                        "sim_week": 2,
                        "sim_lead": 42,
                        "sim_meal": "Meal Plan 1" if "Meal Plan 1" in meal_opts else meal_opts[0],
                        "sim_room": "Room_Type 4" if "Room_Type 4" in room_opts else room_opts[0],
                        "sim_seg": "Online" if "Online" in seg_opts else seg_opts[0],
                        "sim_price": 148.0,
                        "sim_parking": True,
                        "sim_repeat": False,
                        "sim_prev_cancel": 0,
                        "sim_prev_ok": 0,
                        "sim_requests": 2,
                    }
                )

        st.caption("Isi profil reservasi secara manual atau muat salah satu skenario contoh di bawah ini:")
        pr1, pr2, pr3 = st.columns(3)
        pr1.button("Skenario 1 · OTA Lead Time Panjang (195h)", on_click=load_sim_preset, args=("high_risk",), **_stretch_kwargs(st.button))
        pr2.button("Skenario 2 · Tamu Korporat Repeat (5h)", on_click=load_sim_preset, args=("corporate_safe",), **_stretch_kwargs(st.button))
        pr3.button("Skenario 3 · Keluarga + 2 Permintaan Khusus", on_click=load_sim_preset, args=("family_requests",), **_stretch_kwargs(st.button))

        with st.form("single_booking_form"):
            st.markdown("**01 · Profil Tamu & Durasi Menginap**")
            g1, g2, g3 = st.columns(3)
            adults = g1.number_input("Jumlah Dewasa (Adults)", min_value=0, max_value=4, step=1, key="sim_adults")
            children = g1.number_input("Jumlah Anak (Children)", min_value=0, max_value=10, step=1, key="sim_children")
            weekend_nights = g2.number_input("Malam Akhir Pekan (Weekend Nights)", min_value=0, max_value=7, step=1, key="sim_wknd")
            week_nights = g2.number_input("Malam Hari Kerja (Weekday Nights)", min_value=0, max_value=17, step=1, key="sim_week")
            lead = g3.number_input("Lead Time Pemesanan (hari)", min_value=0, max_value=max(450, lead_max), step=1, key="sim_lead")
            arrival = g3.date_input("Tanggal Kedatangan", min_value=min_arr, max_value=max_arr, key="sim_arrival")

            st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
            st.markdown("**02 · Paket Kamar, Segmen & Tarif**")
            b1, b2, b3 = st.columns(3)
            meal = b1.selectbox("Paket Makan (Meal Plan)", meal_opts, key="sim_meal")
            room = b2.selectbox("Tipe Kamar (Room Type)", room_opts, key="sim_room")
            market_segment = b3.selectbox("Segmen Pasar (Market Segment)", seg_opts, key="sim_seg")
            price = b1.number_input("Tarif Kamar Rata-Rata / ADR ($)", min_value=0.0, max_value=600.0, step=5.0, key="sim_price")

            st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
            st.markdown("**03 · Riwayat Tamu, Permintaan Khusus & Ambang Keputusan**")
            h1, h2, h3 = st.columns(3)
            parking = h1.checkbox("Membutuhkan Parkir Mobil", key="sim_parking")
            repeat_guest = h1.checkbox("Tamu Loyal / Pernah Menginap (Repeated)", key="sim_repeat")
            prev_cancel = h2.number_input("Riwayat Pembatalan Sebelumnya", min_value=0, max_value=15, step=1, key="sim_prev_cancel")
            prev_ok = h2.number_input("Riwayat Booking Terlaksana", min_value=0, max_value=60, step=1, key="sim_prev_ok")
            special_req = h3.number_input("Jumlah Permintaan Khusus", min_value=0, max_value=5, step=1, key="sim_requests")
            threshold = st.slider(
                "Ambang Keputusan Risiko (Decision Threshold)",
                min_value=0.20,
                max_value=0.80,
                value=0.50,
                step=0.05,
                help="Reservasi dengan probabilitas pembatalan ≥ ambang ini diklasifikasikan sebagai berisiko tinggi.",
            )

            submitted = st.form_submit_button(
                "Hitung Probabilitas Pembatalan",
                type="primary",
                **_stretch_kwargs(st.form_submit_button),
            )

        if submitted:
            total_guests = int(adults + children)
            total_nights = int(weekend_nights + week_nights)
            if total_guests < 1:
                st.warning("Jumlah tamu minimal 1 orang (Dewasa atau Anak harus > 0).")
            elif total_nights < 1:
                st.warning("Durasi menginap minimal 1 malam (Weekend Nights atau Weekday Nights harus > 0).")
            else:
                row = {
                    "no_of_adults": int(adults),
                    "no_of_children": int(children),
                    "no_of_weekend_nights": int(weekend_nights),
                    "no_of_week_nights": int(week_nights),
                    "lead_time": int(lead),
                    "arrival_year": arrival.year,
                    "arrival_month": arrival.month,
                    "arrival_date": arrival.day,
                    "arrival_dow": arrival.weekday(),
                    "no_of_previous_cancellations": int(prev_cancel),
                    "no_of_previous_bookings_not_canceled": int(prev_ok),
                    "avg_price_per_room": float(price),
                    "no_of_special_requests": int(special_req),
                    "total_nights": total_nights,
                    "total_guests": total_guests,
                    "price_per_person": float(price) / max(total_guests, 1),
                    "required_car_parking_space": int(parking),
                    "repeated_guest": int(repeat_guest),
                    "type_of_meal_plan": meal,
                    "room_type_reserved": room,
                    "market_segment_type": market_segment,
                }
                try:
                    x = build_feature_row(row, artifact["features"])
                    prob = predict_cancel_proba(artifact["model"], x)
                    prob_ok = 1.0 - prob
                    is_high = prob >= threshold
                    accent = CORAL if is_high else JADE
                    verdict = "RISIKO PEMBATALAN TINGGI" if is_high else "RISIKO PEMBATALAN RENDAH"
                    est_val = float(price) * total_nights

                    st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
                    render_section_header(
                        "HASIL PENILAIAN RISIKO",
                        "Skor Probabilitas & Rekomendasi Tindak Lanjut",
                        "Estimasi probabilistik berbasis model Random Forest terlatih pada data historis reservasi.",
                    )

                    r1, r2 = st.columns([1.15, 1.0])
                    with r1:
                        fig_gauge = go.Figure(
                            go.Indicator(
                                mode="gauge+number",
                                value=prob * 100,
                                number={"suffix": "%", "valueformat": ".1f", "font": {"color": IVORY, "size": 42}},
                                title={"text": "Probabilitas Pembatalan", "font": {"color": SLATE_TEXT, "size": 14}},
                                gauge={
                                    "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": MUTED},
                                    "bar": {"color": accent, "thickness": 0.28},
                                    "bgcolor": "rgba(255,255,255,0.05)",
                                    "bordercolor": "rgba(212,175,106,0.28)",
                                    "steps": [
                                        {"range": [0, threshold * 100], "color": "rgba(79, 179, 157, 0.16)"},
                                        {"range": [threshold * 100, 100], "color": "rgba(223, 115, 107, 0.18)"},
                                    ],
                                    "threshold": {
                                        "line": {"color": GOLD_BRIGHT, "width": 4},
                                        "thickness": 0.80,
                                        "value": threshold * 100,
                                    },
                                },
                            )
                        )
                        show_chart(fig_gauge, 310)

                    with r2:
                        st.markdown(
                            f"""
                            <div class="insight-panel" style="border-color:{accent}; margin-bottom:12px;">
                                <div class="insight-tag" style="color:{accent};">KEPUTUSAN MODEL (THRESHOLD {threshold:.0%})</div>
                                <div class="insight-stat" style="color:{accent};">{verdict}</div>
                                <div class="insight-body">
                                    Probabilitas pembatalan tercatat <b>{prob:.1%}</b> (peluang terlaksana <b>{prob_ok:.1%}</b>)
                                    untuk total nilai menginap <b>${est_val:,.2f}</b> ({total_nights} malam, {total_guests} tamu).
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        sc1, sc2 = st.columns(2)
                        sc1.metric("Peluang Batal", f"{prob:.1%}")
                        sc2.metric("Nilai Reservasi", f"${est_val:,.2f}")

                        if is_high:
                            st.warning(
                                "**Rekomendasi Operasional:** Kirimkan konfirmasi ulang otomatis H-14 & H-7, tawarkan fleksibilitas penjadwalan ulang, atau terapkan verifikasi deposit sesuai kebijakan kanal pemesanan."
                            )
                        else:
                            st.success(
                                "**Rekomendasi Operasional:** Pertahankan alur konfirmasi standar dan tawarkan upselling layanan tambahan (sarapan/parkir/late check-out) menjelang kedatangan."
                            )

                    # Simulasi Sensitivitas What-If pada Lead Time
                    lead_grid = sorted(set([0, 7, 14, 30, 60, 90, 120, 180, 240, 300, 360, int(lead)]))
                    what_if_rows = []
                    for lt_val in lead_grid:
                        r_copy = dict(row)
                        r_copy["lead_time"] = lt_val
                        what_if_rows.append(r_copy)
                    x_wi = pd.DataFrame(what_if_rows).loc[:, artifact["features"]]
                    wi_probs = artifact["model"].predict_proba(x_wi)[:, 1]
                    wi_df = pd.DataFrame({"lead_time": lead_grid, "prob": wi_probs})

                    fig_wi = go.Figure()
                    fig_wi.add_trace(
                        go.Scatter(
                            x=wi_df["lead_time"],
                            y=wi_df["prob"],
                            mode="lines+markers",
                            name="Kurva Sensitivitas Lead Time",
                            line={"color": GOLD_BRIGHT, "width": 2.6, "shape": "spline"},
                            marker={"size": 6, "color": GOLD},
                        )
                    )
                    fig_wi.add_trace(
                        go.Scatter(
                            x=[int(lead)],
                            y=[prob],
                            mode="markers+text",
                            name="Profil Tamu Saat Ini",
                            text=[f"Saat ini ({int(lead)}h: {prob:.1%})"],
                            textposition="top center",
                            marker={"size": 13, "color": accent, "line": {"color": IVORY, "width": 2}},
                        )
                    )
                    fig_wi.add_hline(
                        y=threshold,
                        line_dash="dash",
                        line_color=CORAL,
                        annotation_text=f"Ambang Risiko ({threshold:.0%})",
                    )
                    fig_wi.update_layout(
                        title="Analisis Sensitivitas What-If · Pengaruh Perubahan Lead Time untuk Tamu Ini",
                        xaxis_title="Simulasi Lead Time (hari)",
                        yaxis_title="Probabilitas Pembatalan",
                        yaxis={"range": [0, 1.05], "tickformat": ".0%"},
                    )
                    show_chart(fig_wi, 310)

                    with st.expander("Inspeksi Vektor Fitur Input (21 Fitur Model)", expanded=False):
                        st.dataframe(
                            pd.DataFrame([row]).T.rename(columns={0: "Nilai Input"}),
                            **_stretch_kwargs(st.dataframe),
                        )
                except Exception as exc:
                    st.error(f"Terjadi kesalahan saat menjalankan prediksi: {exc}")

    with tab_batch:
        render_section_header(
            "BATCH SCORING RESERVASI",
            "Penilaian Risiko Massal via Unggahan CSV",
            "Unggah berkas CSV berisi kolom fitur model. Fitur turunan (total_nights, total_guests, price_per_person, arrival_dow) dihitung otomatis jika kolom dasarnya tersedia.",
        )
        features = artifact["features"]
        template_df = df.loc[:, features].head(5)
        st.download_button(
            "↓ Unduh Template CSV (5 Contoh Baris)",
            template_df.to_csv(index=False).encode("utf-8"),
            file_name="luxe_hotel_prediction_template.csv",
            mime="text/csv",
        )
        uploaded_file = st.file_uploader("Unggah Berkas CSV Reservasi", type=["csv"], key="bulk_csv_uploader")
        batch_thresh = st.slider("Ambang Keputusan Batch", 0.20, 0.80, 0.50, 0.05, key="batch_thresh_slider")

        if uploaded_file is not None:
            try:
                raw_csv = pd.read_csv(uploaded_file)
                x_bulk, missing_feats = prepare_batch_features(raw_csv, features)
                if missing_feats:
                    st.error("Kolom fitur wajib belum lengkap: " + ", ".join(missing_feats))
                elif x_bulk.isna().any().any():
                    null_cols = x_bulk.columns[x_bulk.isna().any()].tolist()
                    st.error("Ditemukan nilai kosong (NaN) pada kolom: " + ", ".join(null_cols))
                else:
                    probs = artifact["model"].predict_proba(x_bulk)[:, 1]
                    scored = raw_csv.copy()
                    scored["cancellation_probability"] = probs
                    scored["predicted_status"] = np.where(probs >= batch_thresh, "Canceled", "Not_Canceled")
                    scored["risk_tier"] = pd.cut(
                        probs,
                        bins=[-0.01, 0.30, 0.50, 0.75, 1.01],
                        labels=["Rendah (<30%)", "Sedang (30–50%)", "Tinggi (50–75%)", "Sangat Tinggi (≥75%)"],
                    )

                    st.success(f"Berhasil memproses penilaian risiko untuk {len(scored):,} baris reservasi.")
                    bs1, bs2, bs3 = st.columns(3)
                    bs1.metric("Total Baris Diproses", f"{len(scored):,}")
                    bs2.metric("Diprediksi Batal", f"{(scored['predicted_status'] == 'Canceled').sum():,}")
                    bs3.metric("Rata-Rata Skor Risiko", f"{scored['cancellation_probability'].mean():.1%}")

                    fig_hist = px.histogram(
                        scored,
                        x="cancellation_probability",
                        nbins=25,
                        color="predicted_status",
                        color_discrete_map=STATUS_COLORS,
                        title="Distribusi Skor Probabilitas Pembatalan (Batch)",
                        labels={"cancellation_probability": "Probabilitas Pembatalan", "predicted_status": "Prediksi"},
                    )
                    fig_hist.add_vline(x=batch_thresh, line_dash="dash", line_color=GOLD_BRIGHT)
                    fig_hist.update_xaxes(tickformat=".0%")
                    show_chart(fig_hist, 290)

                    st.dataframe(scored.head(100), **_stretch_kwargs(st.dataframe), hide_index=True)
                    st.download_button(
                        "↓ Unduh Hasil Batch Scoring (CSV)",
                        scored.to_csv(index=False).encode("utf-8"),
                        file_name="luxe_hotel_batch_scored.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses berkas CSV: {exc}")


# =============================================================================
# 8. HALAMAN 5: EKSPLORASI DATA & AUDIT METODOLOGI
# =============================================================================
elif selected_page == "Eksplorasi Data":
    render_subpage_header(
        "TRANSPARANSI DATA & AUDIT PIPELINE",
        "Inspeksi Data Reservasi & Dokumentasi Pemodelan",
        "Telusuri catatan reservasi berdasarkan Booking ID, tinjau ringkasan pembersihan data, dan ekspor subset data.",
    )

    search_col, _ = st.columns([1.5, 2.5])
    with search_col:
        query_id = st.text_input("Cari Booking ID", placeholder="Contoh: INN00001")

    view_df = filtered.copy()
    if query_id.strip() and "Booking_ID" in view_df.columns:
        view_df = view_df[view_df["Booking_ID"].astype(str).str.contains(query_id.strip(), case=False, na=False)]

    d1, d2, d3 = st.columns(3)
    d1.metric("Baris Ditampilkan", f"{len(view_df):,}")
    d2.metric("Jumlah Kolom", f"{view_df.shape[1]:,}")
    d3.metric("Sel Kosong (Missing)", f"{int(view_df.isna().sum().sum()):,}")

    st.dataframe(view_df, **_stretch_kwargs(st.dataframe), height=460, hide_index=True)
    st.download_button(
        "↓ Ekspor Tabel Aktif ke CSV",
        view_df.to_csv(index=False).encode("utf-8"),
        file_name="luxe_hotel_explorer_export.csv",
        mime="text/csv",
        disabled=view_df.empty,
    )

    st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
    render_section_header(
        "AUDIT DATA & METODOLOGI",
        "Ringkasan Pipeline Data Mining",
        "Catatan validasi kualitas data, pembagian data latih/uji, dan batasan interpretasi model.",
    )

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Dataset Mentah", f"{results.get('raw_shape', [36275])[0]:,} baris")
    a2.metric("Anomali Tanggal Dihapus", f"{results.get('invalid_dates', 37)} baris")
    a3.metric("Data Latih (80%)", f"{results.get('n_train', 28990):,} baris")
    a4.metric("Data Uji (20%)", f"{results.get('n_test', 7248):,} baris")

    st.markdown(
        """
        **Catatan Metodologi & Interpretasi**
        - **Pembersihan & Rekayasa Fitur:** Dari 36.275 baris awal, sebanyak 37 entri dengan kombinasi tanggal kalender tidak valid dihapus sehingga menghasilkan 36.238 reservasi bersih (`0` missing values). Fitur turunan seperti `total_nights`, `total_guests`, `price_per_person`, dan `arrival_dow` dibentuk secara konsisten sebelum pelatihan model.
        - **Pemodelan & Validasi:** Tiga algoritma klasifikasi (**Logistic Regression**, **Random Forest**, dan **XGBoost**) dievaluasi menggunakan *stratified split* 80:20 dan *3-fold cross-validation*. **Random Forest** dipilih sebagai model utama dengan **ROC-AUC 0,955** dan **F1-Score 0,848**.
        - **Batasan Penggunaan:** Output model berupa estimasi probabilistik berdasarkan pola historis dan berfungsi sebagai pendukung keputusan (*decision support*), bukan kepastian absolut pembatalan tamu.
        """
    )

    with st.expander("Skema Kolom & Tipe Data", expanded=False):
        schema_df = pd.DataFrame(
            {
                "Kolom": df.columns,
                "Tipe Data": [str(df[c].dtype) for c in df.columns],
                "Missing": [int(df[c].isna().sum()) for c in df.columns],
                "Nilai Unik": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.dataframe(schema_df, **_stretch_kwargs(st.dataframe), hide_index=True)


# =============================================================================
# 9. Footer Minimalis
# =============================================================================
st.markdown('<hr class="hairline-sep">', unsafe_allow_html=True)
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;color:#7E8F9F;font-size:0.74rem;padding-bottom:6px;">
        <span>LUXE HOTEL · Reservation &amp; Revenue Intelligence Studio</span>
        <span>Hospitality Analytics · Predictive Cancellation Modeling</span>
    </div>
    """,
    unsafe_allow_html=True,
)
