import json
import os
import re
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import streamlit as st

st.set_page_config(
    page_title="Jakarta ISPU — Sistem Peringatan Dini Kualitas Udara",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "FP-DM-D082-02-DATASET.csv")
SUMMARY_PATH = os.path.join(BASE_DIR, "artifacts", "metrics_summary.json")
MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "best_model.joblib")

SPKU_COORDS = {
    "DKI1 Bundaran HI": {"lat": -6.1950, "lon": 106.8236, "wilayah": "Jakarta Pusat"},
    "DKI2 Kelapa Gading": {"lat": -6.1536, "lon": 106.9056, "wilayah": "Jakarta Utara"},
    "DKI3 Jagakarsa": {"lat": -6.3569, "lon": 106.8037, "wilayah": "Jakarta Selatan"},
    "DKI4 Lubang Buaya": {"lat": -6.2889, "lon": 106.9092, "wilayah": "Jakarta Timur"},
    "DKI5 Kebon Jeruk": {"lat": -6.2073, "lon": 106.7536, "wilayah": "Jakarta Barat"},
}

SIMULATOR_PRESETS = {
    "Risiko Tinggi (Kemarau)": {
        "stasiun": "DKI5 Kebon Jeruk",
        "bulan": 8,
        "dow": 2,
        "unhealthy_today": 1,
        "pm10": 72.0, "pm25": 108.0, "so2": 45.0, "co": 22.0, "o3": 36.0, "no2": 38.0,
        "pm10_lag1": 66.0, "pm25_lag1": 98.0, "so2_lag1": 42.0, "co_lag1": 19.0, "o3_lag1": 31.0, "no2_lag1": 34.0,
    },
    "Transisi Meningkat": {
        "stasiun": "DKI4 Lubang Buaya",
        "bulan": 6,
        "dow": 4,
        "unhealthy_today": 0,
        "pm10": 62.0, "pm25": 92.0, "so2": 38.0, "co": 17.0, "o3": 29.0, "no2": 30.0,
        "pm10_lag1": 55.0, "pm25_lag1": 84.0, "so2_lag1": 35.0, "co_lag1": 15.0, "o3_lag1": 27.0, "no2_lag1": 28.0,
    },
    "Kondisi Aman (Hujan)": {
        "stasiun": "DKI3 Jagakarsa",
        "bulan": 1,
        "dow": 6,
        "unhealthy_today": 0,
        "pm10": 34.0, "pm25": 48.0, "so2": 22.0, "co": 10.0, "o3": 20.0, "no2": 16.0,
        "pm10_lag1": 32.0, "pm25_lag1": 45.0, "so2_lag1": 21.0, "co_lag1": 9.0, "o3_lag1": 19.0, "no2_lag1": 15.0,
    },
}

POLLUTANT_LABELS = [
    ("pm_sepuluh", "PM10"),
    ("pm_duakomalima", "PM2.5"),
    ("sulfur_dioksida", "SO2"),
    ("karbon_monoksida", "CO"),
    ("ozon", "O3"),
    ("nitrogen_dioksida", "NO2"),
]

NAV_PAGES = [
    "Ringkasan & Peta",
    "Simulator Prediksi",
    "Audit Data & EDA",
    "Evaluasi Model",
    "Interpretasi & Lift",
]


def get_theme(mode_name: str) -> dict:
    """Return harmonized Dark or Light design tokens modeled after spkdidgrup."""
    if mode_name == "Terang":
        return {
            "is_light": True,
            "bg": "#F6F6F8",
            "sidebar_bg": "#FFFFFF",
            "card_bg": "#FFFFFF",
            "elevated_bg": "#F4F4F5",
            "hover_bg": "#F4F4F5",
            "track_bg": "#E4E4E7",
            "border": "#E4E4E7",
            "border_hover": "#D4D4D8",
            "border_soft": "#E4E4E7",
            "input_bg": "#FFFFFF",
            "input_border": "#D4D4D8",
            "text": "#18181B",
            "text_hero": "#09090B",
            "text_sec": "#3F3F46",
            "text_muted": "#71717A",
            "brand": "#E5192E",
            "brand_hover": "#C91427",
            "promo_bg": "radial-gradient(circle at top right, rgba(229, 25, 46, 0.10), #FFFFFF 70%)",
            "promo_border": "#E4E4E7",
            "promo_tag": "#BE123C",
            "brand_mark_bg": "#18181B",
            "brand_mark_fg": "#FFFFFF",
            "map_style": "carto-positron",
            "plotly_template": "plotly_white",
            "grid_color": "#E4E4E7",
            "zero_bg": "#F4F4F5",
            "bar_muted": "#A1A1AA",
            "heatmap_mid": "#F4F4F5",
            "heatmap_low": "#2563EB",
            "amber_line": "#D97706",
            "emerald_line": "#059669",
            "blue_line": "#2563EB",
            "callout_bg": "#FFFBEB",
            "callout_border": "#FDE68A",
            "callout_text": "#92400E",
            "pill_rose_bg": "#FFE4E6",
            "pill_rose_fg": "#BE123C",
            "pill_emerald_bg": "#DCFCE7",
            "pill_emerald_fg": "#047857",
            "pill_amber_bg": "#FEF3C7",
            "pill_amber_fg": "#B45309",
            "pill_blue_bg": "#DBEAFE",
            "pill_blue_fg": "#1D4ED8",
            "pill_zinc_bg": "#F4F4F5",
            "pill_zinc_fg": "#3F3F46",
            "gauge_steps": [
                "rgba(16, 185, 129, 0.16)",
                "rgba(245, 158, 11, 0.20)",
                "rgba(229, 25, 46, 0.20)",
            ],
            "gauge_thresh_line": "#18181B",
        }
    return {
        "is_light": False,
        "bg": "#0D0D10",
        "sidebar_bg": "#0A0A0C",
        "card_bg": "#141417",
        "elevated_bg": "#16161B",
        "hover_bg": "#1A1A20",
        "track_bg": "#22222A",
        "border": "#222227",
        "border_hover": "#32323A",
        "border_soft": "#1C1C21",
        "input_bg": "#16161B",
        "input_border": "#24242C",
        "text": "#F4F4F5",
        "text_hero": "#FFFFFF",
        "text_sec": "#D4D4D8",
        "text_muted": "#71717A",
        "brand": "#E5192E",
        "brand_hover": "#C91427",
        "promo_bg": "radial-gradient(circle at top right, rgba(229, 25, 46, 0.22), #141417 65%)",
        "promo_border": "rgba(255, 255, 255, 0.09)",
        "promo_tag": "#FB7185",
        "brand_mark_bg": "#FFFFFF",
        "brand_mark_fg": "#09090B",
        "map_style": "carto-darkmatter",
        "plotly_template": "plotly_dark",
        "grid_color": "#222227",
        "zero_bg": "#1A1A20",
        "bar_muted": "#52525B",
        "heatmap_mid": "#1E1E24",
        "heatmap_low": "#3B82F6",
        "amber_line": "#FBBF24",
        "emerald_line": "#34D399",
        "blue_line": "#60A5FA",
        "callout_bg": "rgba(245, 158, 11, 0.09)",
        "callout_border": "rgba(245, 158, 11, 0.24)",
        "callout_text": "#FDE68A",
        "pill_rose_bg": "rgba(229, 25, 46, 0.16)",
        "pill_rose_fg": "#FB7185",
        "pill_emerald_bg": "rgba(16, 185, 129, 0.15)",
        "pill_emerald_fg": "#34D399",
        "pill_amber_bg": "rgba(245, 158, 11, 0.15)",
        "pill_amber_fg": "#FBBF24",
        "pill_blue_bg": "rgba(59, 130, 246, 0.15)",
        "pill_blue_fg": "#60A5FA",
        "pill_zinc_bg": "#22222A",
        "pill_zinc_fg": "#D4D4D8",
        "gauge_steps": [
            "rgba(16, 185, 129, 0.14)",
            "rgba(245, 158, 11, 0.16)",
            "rgba(229, 25, 46, 0.18)",
        ],
        "gauge_thresh_line": "#F4F4F5",
    }


def inject_custom_css(t: dict) -> None:
    """Apply clean zinc monochrome + crimson accent CSS tuned dynamically for Dark or Light mode."""
    st.markdown(
        f"""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap" rel="stylesheet">
        <style>
        html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            -webkit-font-smoothing: antialiased;
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: transparent !important;
        }}
        .stMarkdown, .stMarkdown p, .stMarkdown li, label, [data-testid="stWidgetLabel"] p {{
            color: {t['text']} !important;
        }}
        code, pre, .mono {{
            font-family: 'JetBrains Mono', ui-monospace, monospace !important;
            font-variant-numeric: tabular-nums;
        }}
        code {{
            background-color: {t['elevated_bg']} !important;
            color: {t['brand']} !important;
            padding: 0.12rem 0.35rem;
            border-radius: 5px;
        }}
        .block-container {{
            max-width: 1560px;
            padding-top: 3.15rem;
            padding-bottom: 2.25rem;
        }}
        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {t['sidebar_bg']} !important;
            border-right: 1px solid {t['border_soft']} !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.35rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 12px;
            padding: 0.52rem 0.78rem;
            margin: 0;
            transition: all 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
            color: {t['text_sec']} !important;
            font-weight: 500;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: {t['hover_bg']};
            border-color: {t['border']};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: {t['brand']} !important;
            border-color: {t['brand']} !important;
            box-shadow: 0 10px 15px -3px rgba(229, 25, 46, 0.25);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none;
        }}
        /* Native inputs / selects / segmented controls adaptation */
        div[data-baseweb="select"] > div,
        div[data-testid="stNumberInput"] input,
        div[data-baseweb="input"] > div {{
            background-color: {t['input_bg']} !important;
            color: {t['text']} !important;
            border-color: {t['input_border']} !important;
        }}
        div[data-baseweb="select"] svg,
        [data-testid="stSidebarHeader"] button svg,
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="stExpandSidebarButton"] svg,
        [data-testid="collapsedControl"] svg {{
            color: {t['text']} !important;
            fill: {t['text']} !important;
        }}
        div[data-testid="stNumberInput"] button {{
            background-color: {t['elevated_bg']} !important;
            color: {t['text']} !important;
            border-color: {t['input_border']} !important;
        }}
        div[data-baseweb="button-group"] button {{
            background-color: {t['elevated_bg']} !important;
            color: {t['text_sec']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
        }}
        div[data-baseweb="button-group"] button[data-testid="stBaseButton-segmented_controlActive"],
        div[data-baseweb="button-group"] button[kind="segmented_controlActive"],
        div[data-baseweb="button-group"] button[aria-checked="true"],
        div[data-baseweb="button-group"] button[aria-pressed="true"] {{
            background-color: {t['brand']} !important;
            color: #FFFFFF !important;
            border-color: {t['brand']} !important;
            box-shadow: 0 4px 10px rgba(229, 25, 46, 0.22);
        }}
        div[data-baseweb="button-group"] button[data-testid="stBaseButton-segmented_controlActive"] p,
        div[data-baseweb="button-group"] button[kind="segmented_controlActive"] p,
        div[data-baseweb="button-group"] button[aria-checked="true"] p,
        div[data-baseweb="button-group"] button[aria-pressed="true"] p {{
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        span[data-baseweb="tag"] {{
            background-color: {t['pill_rose_bg']} !important;
            color: {t['pill_rose_fg']} !important;
        }}
        /* Primary CTA buttons */
        div[data-testid="stFormSubmitButton"] > button,
        button[kind="primary"] {{
            background-color: {t['brand']} !important;
            color: #FFFFFF !important;
            border: 1px solid {t['brand']} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            box-shadow: 0 10px 15px -3px rgba(229, 25, 46, 0.25) !important;
        }}
        div[data-testid="stFormSubmitButton"] > button:hover,
        button[kind="primary"]:hover {{
            background-color: {t['brand_hover']} !important;
            border-color: {t['brand_hover']} !important;
        }}
        div[data-testid="stFormSubmitButton"] > button p {{
            color: #FFFFFF !important;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stForm"] {{
            background-color: {t['card_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 16px !important;
        }}
        hr {{
            border-color: {t['border_soft']} !important;
        }}
        /* Brand block in sidebar */
        .brand-row {{
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid {t['border_soft']};
            margin-bottom: 0.9rem;
        }}
        .brand-mark {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: {t['brand_mark_bg']};
            color: {t['brand_mark_fg']};
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 800;
            font-size: 0.9rem;
            letter-spacing: -0.04em;
            border-bottom: 3px solid {t['brand']};
            flex-shrink: 0;
        }}
        .brand-name {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text_hero']};
            line-height: 1.2;
        }}
        .brand-name span {{ color: {t['brand']}; }}
        .brand-sub {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {t['text_muted']};
            margin-top: 2px;
        }}
        .nav-section-lbl {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t['text_muted']};
            margin-bottom: 0.45rem;
            margin-top: 0.5rem;
        }}
        .sidebar-promo {{
            margin-top: 1.15rem;
            background: {t['promo_bg']};
            border: 1px solid {t['promo_border']};
            border-radius: 16px;
            padding: 1rem;
        }}
        .sidebar-promo-tag {{
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t['promo_tag']};
            margin-bottom: 0.3rem;
        }}
        .sidebar-promo-title {{
            font-size: 0.88rem;
            font-weight: 700;
            color: {t['text_hero']};
            margin-bottom: 0.25rem;
        }}
        .sidebar-promo-copy {{
            font-size: 0.76rem;
            color: {t['text_muted']};
            line-height: 1.45;
            margin-bottom: 0.7rem;
        }}
        .sidebar-promo-stat {{
            display: flex;
            justify-content: space-between;
            font-size: 0.74rem;
            padding-top: 0.55rem;
            border-top: 1px solid {t['border_soft']};
            color: {t['text_sec']};
        }}
        /* Top bar */
        .topbar {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.85rem;
            padding-bottom: 0.9rem;
            border-bottom: 1px solid {t['border_soft']};
            margin-bottom: 1.15rem;
        }}
        .context-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: {t['elevated_bg']};
            border: 1px solid {t['input_border']};
            border-radius: 12px;
            padding: 0.48rem 0.9rem;
            font-size: 0.8rem;
            font-weight: 500;
            color: {t['text']};
        }}
        .dot-red {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: {t['brand']};
            display: inline-block;
            box-shadow: 0 0 8px rgba(229, 25, 46, 0.55);
        }}
        .topbar-right {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.55rem;
        }}
        .chip-dark {{
            background: {t['elevated_bg']};
            border: 1px solid {t['input_border']};
            border-radius: 10px;
            padding: 0.42rem 0.75rem;
            font-size: 0.76rem;
            color: {t['text_sec']};
            font-weight: 500;
        }}
        .profile-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: {t['elevated_bg']};
            border: 1px solid {t['input_border']};
            border-radius: 999px;
            padding: 0.34rem 0.8rem 0.34rem 0.42rem;
            font-size: 0.76rem;
            color: {t['text_hero']};
            font-weight: 600;
        }}
        .avatar-dot {{
            width: 22px;
            height: 22px;
            border-radius: 50%;
            background: {t['brand']};
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.65rem;
            font-weight: 700;
        }}
        /* Cards */
        .z-card {{
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 16px;
            padding: 1.15rem 1.2rem;
            margin-bottom: 1rem;
            transition: border-color 0.15s ease;
        }}
        .z-card:hover {{
            border-color: {t['border_hover']};
        }}
        .kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 0.85rem;
        }}
        .kpi-title {{
            font-size: 0.84rem;
            font-weight: 600;
            color: {t['text_hero']};
            line-height: 1.3;
        }}
        .kpi-sub {{
            font-size: 0.74rem;
            color: {t['text_muted']};
            margin-top: 2px;
        }}
        .kpi-link {{
            background: {t['elevated_bg']};
            border: 1px solid {t['border']};
            color: {t['text_muted']};
            border-radius: 8px;
            padding: 0.22rem 0.5rem;
            font-size: 0.71rem;
            font-weight: 500;
            white-space: nowrap;
        }}
        .kpi-bottom {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
        }}
        .kpi-value-wrap {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }}
        .kpi-val {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.72rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: {t['text_hero']};
            line-height: 1.1;
        }}
        .kpi-foot {{
            font-size: 0.72rem;
            color: {t['text_muted']};
            white-space: nowrap;
        }}
        .pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.18rem 0.52rem;
            border-radius: 8px;
            font-size: 0.71rem;
            font-weight: 600;
            white-space: nowrap;
        }}
        .pill-emerald {{ background: {t['pill_emerald_bg']}; color: {t['pill_emerald_fg']}; }}
        .pill-rose {{ background: {t['pill_rose_bg']}; color: {t['pill_rose_fg']}; }}
        .pill-amber {{ background: {t['pill_amber_bg']}; color: {t['pill_amber_fg']}; }}
        .pill-blue {{ background: {t['pill_blue_bg']}; color: {t['pill_blue_fg']}; }}
        .pill-zinc {{ background: {t['pill_zinc_bg']}; color: {t['pill_zinc_fg']}; }}
        .strip-card {{
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 1rem;
        }}
        .strip-lbl {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t['text_muted']};
            margin-bottom: 0.35rem;
        }}
        .strip-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }}
        .strip-val {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.05rem;
            font-weight: 700;
            color: {t['text_hero']};
        }}
        .sec-head {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            margin-bottom: 0.65rem;
        }}
        .sec-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text_hero']};
            margin: 0;
        }}
        .sec-sub {{
            font-size: 0.76rem;
            color: {t['text_muted']};
            margin: 0.15rem 0 0 0;
        }}
        .rank-row {{
            padding: 0.68rem 0;
            border-bottom: 1px solid {t['border']};
        }}
        .rank-row:last-child {{ border-bottom: none; padding-bottom: 0; }}
        .rank-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.25rem;
        }}
        .rank-left {{ display: flex; align-items: center; gap: 0.5rem; }}
        .rank-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.15rem 0.45rem;
            border-radius: 6px;
        }}
        .rank-1 {{ background: {t['brand']}; color: #FFFFFF; }}
        .rank-n {{ background: {t['track_bg']}; color: {t['text_muted']}; }}
        .rank-name {{ font-size: 0.84rem; font-weight: 600; color: {t['text_hero']}; }}
        .rank-meta {{ font-size: 0.74rem; color: {t['text_muted']}; margin-bottom: 0.35rem; }}
        .bar-track {{
            width: 100%;
            height: 6px;
            background: {t['track_bg']};
            border-radius: 999px;
            overflow: hidden;
        }}
        .bar-fill-red {{ height: 100%; background: {t['brand']}; border-radius: 999px; }}
        .bar-fill-zinc {{ height: 100%; background: {t['bar_muted']}; border-radius: 999px; }}
        .ispu-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem 1rem;
            padding: 0.6rem 0.9rem;
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            margin-bottom: 1rem;
            align-items: center;
        }}
        .ispu-strip-lbl {{
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t['text_muted']};
            margin-right: 0.25rem;
        }}
        .ispu-item {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.75rem;
            color: {t['text_sec']};
        }}
        .ispu-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
        .amber-callout {{
            background: {t['callout_bg']};
            border: 1px solid {t['callout_border']};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            color: {t['callout_text']};
            font-size: 0.82rem;
            line-height: 1.5;
            margin-bottom: 1rem;
        }}
        .table-wrap {{
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 16px;
            overflow-x: auto;
            margin-bottom: 1rem;
        }}
        .z-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.81rem;
        }}
        .z-table th {{
            text-align: left;
            padding: 0.8rem 0.95rem;
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.055em;
            color: {t['text_muted']};
            border-bottom: 1px solid {t['border']};
            white-space: nowrap;
        }}
        .z-table th.num, .z-table td.num {{
            text-align: right;
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }}
        .z-table td {{
            padding: 0.72rem 0.95rem;
            border-bottom: 1px solid {t['border_soft']};
            color: {t['text']};
            vertical-align: middle;
        }}
        .z-table tr:last-child td {{ border-bottom: none; }}
        .z-table tr:hover td {{ background: {t['hover_bg']}; }}
        .code-red {{
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: {t['brand']};
            font-size: 0.76rem;
        }}
        .inline-bar-wrap {{
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 0.55rem;
        }}
        .inline-track {{
            width: 68px;
            height: 5px;
            background: {t['track_bg']};
            border-radius: 999px;
            overflow: hidden;
            display: inline-block;
            vertical-align: middle;
        }}
        .inline-fill {{ display: block; height: 100%; background: {t['brand']}; border-radius: 999px; }}
        .outcome-card {{
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
        }}
        .outcome-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {t['text_hero']};
            margin: 0.5rem 0 0.35rem 0;
        }}
        .outcome-desc {{
            font-size: 0.84rem;
            color: {t['text_sec']};
            line-height: 1.55;
            margin: 0;
        }}
        .legend-note {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem 0.9rem;
            background: {t['elevated_bg']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 0.45rem 0.78rem;
            margin-top: -0.25rem;
            margin-bottom: 0.95rem;
            font-size: 0.73rem;
            color: {t['text_sec']};
        }}
        .legend-note-title {{
            font-weight: 700;
            text-transform: uppercase;
            font-size: 0.66rem;
            letter-spacing: 0.05em;
            color: {t['text_muted']};
        }}
        .legend-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
        }}
        .legend-swatch {{
            width: 9px;
            height: 9px;
            border-radius: 3px;
            display: inline-block;
            flex-shrink: 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def norm_stasiun(s: str) -> str:
    """Normalize raw station text into 5 clean SPKU labels."""
    s = re.sub(r"\s+", " ", str(s).upper().strip())
    for code, label in [
        ("DKI1", "DKI1 Bundaran HI"),
        ("DKI2", "DKI2 Kelapa Gading"),
        ("DKI3", "DKI3 Jagakarsa"),
        ("DKI4", "DKI4 Lubang Buaya"),
        ("DKI5", "DKI5 Kebon Jeruk"),
    ]:
        if s.startswith(code):
            return label
    return s


@st.cache_data
def load_raw_data() -> pd.DataFrame:
    """Load and lightly enrich raw ISPU CSV for interactive exploration."""
    df = pd.read_csv(DATA_PATH)
    df["stasiun_clean"] = df["stasiun"].apply(norm_stasiun)
    df["tahun"] = df["periode_data"] // 100
    df["date"] = pd.to_datetime(
        dict(year=df["tahun"], month=df["bulan"], day=df["tanggal"]), errors="coerce"
    )
    df["is_unhealthy"] = df["kategori"].isin(["TIDAK SEHAT", "SANGAT TIDAK SEHAT"]).astype(int)
    return df


@st.cache_data
def load_summary() -> dict:
    """Load precomputed pipeline metrics and audit metadata."""
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model():
    """Load trained next-day classification pipeline."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def compute_oot_evaluation(df_raw: pd.DataFrame, _model) -> tuple[np.ndarray, np.ndarray]:
    """Recompute exact causal feature engineering & Out-of-Time (Jul-Nov 2025) probabilities."""
    pollutants = [c for c, _ in POLLUTANT_LABELS]
    df_clean = df_raw[df_raw["date"].notna()].copy()
    df_clean = df_clean[~df_clean["kategori"].isin(["TIDAK ADA DATA"]) & df_clean["kategori"].notna()].copy()
    df_clean = df_clean.sort_values(["stasiun_clean", "date"]).reset_index(drop=True)

    for c in pollutants:
        df_clean[f"{c}_lag1"] = df_clean.groupby("stasiun_clean")[c].shift(1)
        df_clean[f"{c}_diff1"] = df_clean[c] - df_clean[f"{c}_lag1"]
        df_clean[f"{c}_roll3"] = df_clean.groupby("stasiun_clean")[c].transform(lambda x: x.rolling(3, min_periods=1).mean())
        df_clean[f"{c}_roll7"] = df_clean.groupby("stasiun_clean")[c].transform(lambda x: x.rolling(7, min_periods=1).mean())

    df_clean["is_unhealthy_today"] = df_clean["is_unhealthy"]
    df_clean["day_of_week"] = df_clean["date"].dt.dayofweek
    df_clean["bulan_sin"] = np.sin(2 * np.pi * df_clean["bulan"] / 12.0)
    df_clean["bulan_cos"] = np.cos(2 * np.pi * df_clean["bulan"] / 12.0)

    df_clean["next_date"] = df_clean.groupby("stasiun_clean")["date"].shift(-1)
    df_clean["next_unhealthy"] = df_clean.groupby("stasiun_clean")["is_unhealthy"].shift(-1)
    df_clean["day_diff"] = (df_clean["next_date"] - df_clean["date"]).dt.days

    df_model = df_clean[df_clean["day_diff"] == 1].dropna(subset=["next_unhealthy"]).copy()
    df_model["y"] = df_model["next_unhealthy"].astype(int)
    df_model = df_model.sort_values(["date", "stasiun_clean"]).reset_index(drop=True)

    test_df = df_model[df_model["date"] >= "2025-07-01"].copy()
    num_features = (
        pollutants
        + [f"{c}_lag1" for c in pollutants]
        + [f"{c}_diff1" for c in pollutants]
        + [f"{c}_roll3" for c in pollutants]
        + [f"{c}_roll7" for c in pollutants]
        + ["is_unhealthy_today", "day_of_week", "bulan_sin", "bulan_cos"]
    )
    X_test = test_df[num_features + ["stasiun_clean"]]
    y_test = test_df["y"].to_numpy()
    probs_test = _model.predict_proba(X_test)[:, 1]
    return y_test, probs_test


def render_plot(fig: go.Figure, t: dict, key: str | None = None) -> None:
    """Render a Plotly figure with explicit Dark/Light font & axis contrast."""
    fig.update_layout(
        font={"family": "Inter, sans-serif", "color": t["text"]},
        legend={"font": {"color": t["text"]}},
    )
    fig.update_xaxes(tickfont={"color": t["text_sec"]}, title_font={"color": t["text"]})
    fig.update_yaxes(tickfont={"color": t["text_sec"]}, title_font={"color": t["text"]})
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key)


def compute_station_stats(df_src: pd.DataFrame) -> pd.DataFrame:
    """Aggregate valid observation statistics per SPKU station."""
    rows = []
    for stasiun_name, meta in SPKU_COORDS.items():
        sub = df_src[df_src["stasiun_clean"] == stasiun_name]
        n_obs = int(len(sub))
        n_bad = int(sub["is_unhealthy"].sum()) if n_obs > 0 else 0
        pct = (n_bad / n_obs * 100.0) if n_obs > 0 else 0.0
        avg_pm25 = float(sub["pm_duakomalima"].mean()) if n_obs > 0 and sub["pm_duakomalima"].notna().any() else 0.0
        rows.append(
            {
                "stasiun_clean": stasiun_name,
                "code": stasiun_name.split()[0],
                "wilayah": meta["wilayah"],
                "lat": meta["lat"],
                "lon": meta["lon"],
                "observasi": n_obs,
                "hari_unhealthy": n_bad,
                "pct_unhealthy": round(pct, 2),
                "avg_pm25": round(avg_pm25, 1),
            }
        )
    return pd.DataFrame(rows).sort_values("pct_unhealthy", ascending=False).reset_index(drop=True)


def render_topbar(active_page: str, summary: dict, t: dict) -> None:
    """Render clean sticky-style top bar."""
    top_st = max(summary["dataset"]["station_summary"], key=lambda x: x["Persentase_Tidak_Sehat"])
    page_desc = {
        "Ringkasan & Peta": "Pemantauan Kualitas Udara & Peringatan Dini DKI Jakarta (t+1)",
        "Simulator Prediksi": "Simulasi Risiko Udara Besok Berbasis Random Forest",
        "Audit Data & EDA": "Kualitas Data Mentah & Analisis Eksploratif Polutan",
        "Evaluasi Model": "Validasi Silang Temporal & Uji Out-of-Time (Jul-Nov 2025)",
        "Interpretasi & Lift": "Faktor Penentu Risiko & Evaluasi Decile Lift Operasional",
    }[active_page]

    st.markdown(
        f"""
        <div class="topbar">
            <div class="context-pill">
                <span class="dot-red"></span>
                <span>{page_desc}</span>
            </div>
            <div class="topbar-right">
                <span class="chip-dark">Hotspot: <b style="color:{t['pill_rose_fg']};">{top_st['stasiun_clean']}</b> (<span class="mono">{top_st['Persentase_Tidak_Sehat']:.2f}%</span>)</span>
                <span class="chip-dark mono">Jan 2024 - Nov 2025</span>
                <span class="profile-pill">
                    <span class="avatar-dot">K2</span>
                    <span>Kelas D082 / Kelompok 02</span>
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ispu_strip(t: dict) -> None:
    """Render compact Permen LHK ISPU reference strip."""
    cats = [
        ("Baik", "0-50", t["emerald_line"]),
        ("Sedang", "51-100", t["blue_line"]),
        ("Tidak Sehat", "101-200", t["amber_line"]),
        ("Sangat Tidak Sehat", "201-300", t["brand"]),
        ("Berbahaya", ">300", t["text_muted"]),
    ]
    items_html = "".join(
        f'<span class="ispu-item">'
        f'<span class="ispu-dot" style="background:{dot};"></span>'
        f'<span>{lbl}</span>'
        f'<span class="mono" style="color:{t["text_muted"]}; font-size:0.7rem;">({rng})</span>'
        f'</span>'
        for lbl, rng, dot in cats
    )
    st.markdown(
        f'<div class="ispu-strip"><span class="ispu-strip-lbl">Standar Permen LHK P.14/2020</span>{items_html}</div>',
        unsafe_allow_html=True,
    )


def render_legend_note(items: list[tuple[str, str]], t: dict, title: str = "Arti Warna") -> None:
    """Render a compact inline color legend strip below a chart, matrix, or table."""
    chips = "".join(
        f'<span class="legend-chip">'
        f'<span class="legend-swatch" style="background:{color};"></span>'
        f'<span>{label}</span>'
        f'</span>'
        for color, label in items
    )
    st.markdown(
        f'<div class="legend-note"><span class="legend-note-title">{title}:</span>{chips}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(title: str, subtitle: str, value: str, pill_text: str, pill_cls: str, foot: str, tag: str = "Metrik") -> str:
    """Return HTML markup for a tactile zinc KPI card."""
    return (
        f'<div class="z-card">'
        f'  <div class="kpi-top">'
        f'    <div><div class="kpi-title">{title}</div><div class="kpi-sub">{subtitle}</div></div>'
        f'    <span class="kpi-link">{tag}</span>'
        f'  </div>'
        f'  <div class="kpi-bottom">'
        f'    <div class="kpi-value-wrap">'
        f'      <span class="kpi-val">{value}</span>'
        f'      <span class="pill {pill_cls}">{pill_text}</span>'
        f'    </div>'
        f'    <span class="kpi-foot">{foot}</span>'
        f'  </div>'
        f'</div>'
    )


def build_jakarta_map(station_df: pd.DataFrame, t: dict) -> go.Figure:
    """Render Jakarta SPKU spatial map synced to Dark or Light basemap."""
    fig = go.Figure()
    fig.add_trace(
        go.Scattermap(
            lat=station_df["lat"],
            lon=station_df["lon"],
            mode="markers",
            marker={
                "size": 24 + station_df["pct_unhealthy"] * 1.1,
                "color": [t["brand"] if v >= 10 else t["text_muted"] for v in station_df["pct_unhealthy"]],
                "opacity": 0.22,
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=station_df["lat"],
            lon=station_df["lon"],
            mode="markers",
            text=station_df["stasiun_clean"],
            marker={
                "size": 13 + station_df["pct_unhealthy"] * 0.6,
                "color": station_df["pct_unhealthy"],
                "colorscale": [[0.0, t["emerald_line"]], [0.45, t["amber_line"]], [1.0, t["brand"]]],
                "cmin": 0,
                "cmax": max(20.0, float(station_df["pct_unhealthy"].max()) + 2.0),
                "showscale": True,
                "colorbar": {
                    "title": {"text": "% Tidak Sehat+", "font": {"color": t["text"], "size": 11}},
                    "thickness": 10,
                    "tickfont": {"color": t["text_sec"], "size": 10},
                },
            },
            customdata=np.stack(
                [
                    station_df["stasiun_clean"],
                    station_df["wilayah"],
                    station_df["observasi"],
                    station_df["hari_unhealthy"],
                    station_df["pct_unhealthy"],
                    station_df["avg_pm25"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "Observasi Valid: %{customdata[2]:,}<br>"
                "Hari TIDAK SEHAT+: %{customdata[3]} (%{customdata[4]:.2f}%)<br>"
                "Rata-rata PM2.5: %{customdata[5]:.1f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_layout(
        map={"style": t["map_style"], "center": {"lat": -6.235, "lon": 106.835}, "zoom": 10.15},
        height=375,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_monthly_area_chart(df_valid: pd.DataFrame, t: dict) -> go.Figure:
    """Render theme-aware crimson area line chart for monthly PM2.5."""
    pm_df = df_valid.groupby("periode_data")["pm_duakomalima"].mean().sort_index().reset_index()
    pm_df["periode_str"] = pm_df["periode_data"].apply(lambda p: f"{int(p)//100}-{int(p)%100:02d}")

    fig = go.Figure(
        go.Scatter(
            x=pm_df["periode_str"],
            y=pm_df["pm_duakomalima"],
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(229, 25, 46, 0.14)",
            line={"color": t["brand"], "width": 2.5},
            marker={"size": 6, "color": t["card_bg"], "line": {"color": t["brand"], "width": 2}},
            hovertemplate="Periode: %{x}<br>Rata-rata PM2.5: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=100,
        line_dash="dot",
        line_color=t["amber_line"],
        annotation_text="Ambang Tidak Sehat (100)",
        annotation_font={"color": t["amber_line"], "size": 11},
    )
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["card_bg"],
        plot_bgcolor=t["card_bg"],
        height=290,
        margin=dict(l=8, r=12, t=12, b=30),
        font={"family": "Inter, sans-serif", "color": t["text_muted"], "size": 11},
        xaxis={
            "type": "category",
            "tickangle": -40,
            "showgrid": False,
            "tickfont": {"family": "JetBrains Mono, monospace", "size": 10, "color": t["text_muted"]},
        },
        yaxis={
            "title": "Indeks PM2.5",
            "gridcolor": t["grid_color"],
            "zeroline": False,
            "tickfont": {"family": "JetBrains Mono, monospace", "size": 10, "color": t["text_muted"]},
        },
    )
    return fig


def build_feature_row(
    stasiun_clean: str,
    bulan: int,
    dow: int,
    unhealthy_today: int,
    today_vals: dict,
    lag1_vals: dict,
) -> pd.DataFrame:
    """Build exact feature vector expected by the trained scikit-learn pipeline."""
    row = {
        "is_unhealthy_today": unhealthy_today,
        "day_of_week": dow,
        "bulan_sin": float(np.sin(2 * np.pi * bulan / 12.0)),
        "bulan_cos": float(np.cos(2 * np.pi * bulan / 12.0)),
        "stasiun_clean": stasiun_clean,
    }
    for col, _ in POLLUTANT_LABELS:
        v_t = float(today_vals[col])
        v_l1 = float(lag1_vals[col])
        avg_2d = (v_t + v_l1) / 2.0
        row[col] = v_t
        row[f"{col}_lag1"] = v_l1
        row[f"{col}_diff1"] = v_t - v_l1
        row[f"{col}_roll3"] = avg_2d
        row[f"{col}_roll7"] = avg_2d
    return pd.DataFrame([row])


def build_risk_gauge(prob: float, threshold: float, t: dict) -> go.Figure:
    """Create a theme-aware Plotly gauge indicator centered around optimal threshold."""
    prob_pct = prob * 100.0
    thresh_pct = threshold * 100.0
    bar_color = t["brand"] if prob >= threshold else (t["amber_line"] if prob >= threshold * 0.8 else t["emerald_line"])

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=prob_pct,
            number={
                "suffix": "%",
                "valueformat": ".2f",
                "font": {"size": 34, "family": "JetBrains Mono, monospace", "color": t["text_hero"]},
            },
            delta={
                "reference": thresh_pct,
                "valueformat": ".2f",
                "suffix": "% vs threshold",
                "increasing": {"color": t["brand"]},
                "decreasing": {"color": t["emerald_line"]},
                "font": {"family": "JetBrains Mono, monospace", "size": 13},
            },
            title={"text": "PROBABILITAS RISIKO BESOK (t+1)", "font": {"size": 11, "color": t["text_muted"]}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": t["text_muted"],
                    "tickfont": {"family": "JetBrains Mono, monospace", "size": 10, "color": t["text_muted"]},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": t["bg"],
                "borderwidth": 1,
                "bordercolor": t["border"],
                "steps": [
                    {"range": [0, thresh_pct], "color": t["gauge_steps"][0]},
                    {"range": [thresh_pct, 70], "color": t["gauge_steps"][1]},
                    {"range": [70, 100], "color": t["gauge_steps"][2]},
                ],
                "threshold": {
                    "line": {"color": t["gauge_thresh_line"], "width": 2.5},
                    "thickness": 0.84,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(l=20, r=20, t=46, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": t["text"]},
    )
    return fig


def build_confusion_matrix_fig(cm: np.ndarray, t: dict) -> go.Figure:
    """Create theme-aware Confusion Matrix heatmap with high-contrast cell labels."""
    z = [[int(cm[0][0]), int(cm[0][1])], [int(cm[1][0]), int(cm[1][1])]]
    labels = [
        [f"TN: {cm[0][0]}", f"FP: {cm[0][1]}"],
        [f"FN: {cm[1][0]}", f"TP: {cm[1][1]}"],
    ]
    cscale = [[0.0, t["zero_bg"]], [0.45, "#B91C1C" if not t["is_light"] else "#FB7185"], [1.0, t["brand"]]]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred: Aman", "Pred: TIDAK SEHAT+"],
            y=["Aktual: Aman", "Aktual: TIDAK SEHAT+"],
            colorscale=cscale,
            showscale=False,
        )
    )
    max_z = max(max(row) for row in z) or 1
    annotations = []
    for yi, y_lbl in enumerate(["Aktual: Aman", "Aktual: TIDAK SEHAT+"]):
        for xi, x_lbl in enumerate(["Pred: Aman", "Pred: TIDAK SEHAT+"]):
            val = z[yi][xi]
            txt_col = "#FFFFFF" if (not t["is_light"] or val / max_z >= 0.45) else "#18181B"
            annotations.append(
                dict(
                    x=x_lbl,
                    y=y_lbl,
                    text=f"<b>{labels[yi][xi]}</b>",
                    showarrow=False,
                    font={"family": "JetBrains Mono, monospace", "size": 15, "color": txt_col},
                )
            )
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["card_bg"],
        plot_bgcolor=t["card_bg"],
        height=330,
        margin=dict(l=20, r=20, t=16, b=36),
        yaxis={"autorange": "reversed"},
        annotations=annotations,
    )
    return fig


def page_ringkasan(df_raw: pd.DataFrame, summary: dict, t: dict) -> None:
    """Page 1: Executive Overview, Spatial Map, Station Ranking, and Monthly Trend."""
    df_valid = df_raw[
        df_raw["date"].notna() & (~df_raw["kategori"].isin(["TIDAK ADA DATA"])) & df_raw["kategori"].notna()
    ].copy()

    f_left, f_right = st.columns([2.2, 1])
    with f_left:
        st.markdown(
            '<div class="sec-head"><div><h3 class="sec-title">Ikhtisar Kualitas Udara DKI Jakarta</h3>'
            '<p class="sec-sub">Ringkasan audit dataset riil dan sebaran historis hari TIDAK SEHAT+ di 5 stasiun SPKU.</p></div></div>',
            unsafe_allow_html=True,
        )
    with f_right:
        year_opt = st.segmented_control(
            "Periode",
            options=["Semua (2024-2025)", "2024", "2025"],
            default="Semua (2024-2025)",
            label_visibility="collapsed",
        )

    df_src = df_valid if year_opt in (None, "Semua (2024-2025)") else df_valid[df_valid["tahun"] == int(year_opt)]
    station_df = compute_station_stats(df_src)
    top_st = station_df.iloc[0]
    best_test = next(x for x in summary["test_results"] if "t=0.46" in x["Model"])
    top_lift = summary["decile_lift"][0]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(render_kpi_card("Observasi Harian Valid", "Data bersih siap analisis", f"{len(df_src):,}", f"{len(df_src)/max(summary['dataset']['raw_rows'],1)*100:.1f}% Valid", "pill-emerald", "5 SPKU", "Dataset"), unsafe_allow_html=True)
    c2.markdown(render_kpi_card("Stasiun Risiko Tertinggi", top_st["wilayah"], f"{top_st['pct_unhealthy']:.2f}%", top_st["code"], "pill-rose", f"{top_st['hari_unhealthy']} hari", "Peringkat #1"), unsafe_allow_html=True)
    c3.markdown(render_kpi_card("Performa Model Terbaik", "Random Forest (Tuned)", f"{best_test['ROC_AUC']:.4f}", f"Recall {best_test['Recall']*100:.1f}%", "pill-blue", "ROC-AUC", "Out-of-Time"), unsafe_allow_html=True)
    c4.markdown(render_kpi_card("Ambang Peringatan Dini", "Optimal F1 Threshold (OOF)", f"{summary['optimal_threshold']*100:.2f}%", f"Lift {top_lift['Lift']:.2f}x", "pill-amber", "Desil D1", "Kalibrasi"), unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    strip_items = [
        (s1, "PASANGAN SEKUENSIAL (t -> t+1)", f"{summary['dataset']['sequential_rows']:,}", "Bebas Leakage", "pill-emerald"),
        (s2, "TRAIN KRONOLOGIS (2024-H1 2025)", f"{summary['dataset']['train_rows']:,}", f"{summary['dataset']['train_pos']} Positif", "pill-zinc"),
        (s3, "UJI OUT-OF-TIME (JUL-NOV 2025)", f"{summary['dataset']['test_rows']:,}", f"{summary['dataset']['test_pos']} Positif", "pill-zinc"),
        (s4, "CUMULATIVE GAIN TOP 10% (D1)", f"{top_lift['Cum_Gain (%)']:.2f}%", f"{top_lift['Hari_Tidak_Sehat']}/78 Hari", "pill-rose"),
    ]
    for col, lbl, val, badge, b_cls in strip_items:
        col.markdown(
            f'<div class="strip-card"><div class="strip-lbl">{lbl}</div>'
            f'<div class="strip-row"><span class="strip-val">{val}</span>'
            f'<span class="pill {b_cls}">{badge}</span></div></div>',
            unsafe_allow_html=True,
        )

    render_ispu_strip(t)

    left_col, right_col = st.columns([1.62, 1])

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="sec-head" style="margin-bottom:0.55rem;"><div>'
                '<h3 class="sec-title">Peta Spasial 5 Titik SPKU DKI Jakarta</h3>'
                '<p class="sec-sub">Distribusi geografis stasiun pemantau dan proporsi hari TIDAK SEHAT+ aktual.</p>'
                '</div><span class="kpi-link">GIS View</span></div>',
                unsafe_allow_html=True,
            )
            render_plot(build_jakarta_map(station_df, t), t)
            render_legend_note(
                [
                    (t["emerald_line"], "Risiko rendah (<8%)"),
                    (t["amber_line"], "Risiko menengah (8-12%)"),
                    (t["brand"], "Hotspot tinggi (>=12% & radius halo)"),
                ],
                t,
                title="Arti Warna Peta",
            )

        with st.container(border=True):
            st.markdown(
                '<div class="sec-head" style="margin-bottom:0.25rem;"><div>'
                '<h3 class="sec-title">Tren Bulanan Indeks PM2.5</h3>'
                '<p class="sec-sub">Pergerakan rata-rata bulanan polutan dominan terhadap ambang Tidak Sehat (100).</p>'
                '</div><span class="kpi-link">Time Series</span></div>',
                unsafe_allow_html=True,
            )
            render_plot(build_monthly_area_chart(df_src, t), t)

    with right_col:
        max_pct = max(float(station_df["pct_unhealthy"].max()), 1.0)
        rows_html = []
        for idx, r in station_df.iterrows():
            rank_cls = "rank-1" if idx == 0 else "rank-n"
            bar_cls = "bar-fill-red" if idx == 0 else "bar-fill-zinc"
            fill_w = min(100.0, max(6.0, (r["pct_unhealthy"] / max_pct) * 100.0))
            badge_cls = "pill-rose" if idx == 0 else ("pill-amber" if r["pct_unhealthy"] >= 9.0 else "pill-zinc")
            rows_html.append(
                f'<div class="rank-row">'
                f'  <div class="rank-top">'
                f'    <span class="rank-left">'
                f'      <span class="rank-badge {rank_cls}">#{idx+1}</span>'
                f'      <span class="rank-name">{r["stasiun_clean"]}</span>'
                f'    </span>'
                f'    <span class="pill {badge_cls} mono">{r["pct_unhealthy"]:.2f}%</span>'
                f'  </div>'
                f'  <div class="rank-meta">{r["wilayah"]} · <span class="mono">{r["hari_unhealthy"]}/{r["observasi"]}</span> hari · PM2.5 <span class="mono">{r["avg_pm25"]:.1f}</span></div>'
                f'  <div class="bar-track"><div class="{bar_cls}" style="width:{fill_w:.1f}%;"></div></div>'
                f'</div>'
            )

        st.markdown(
            f'<div class="z-card">'
            f'  <div class="sec-head"><div><h3 class="sec-title">Peringkat Risiko Stasiun</h3>'
            f'  <p class="sec-sub">Urutan SPKU berdasarkan proporsi hari TIDAK SEHAT+.</p></div>'
            f'  <span class="kpi-link">5 SPKU</span></div>'
            f'  {"".join(rows_html)}'
            f'</div>',
            unsafe_allow_html=True,
        )
        render_legend_note(
            [
                (t["brand"], "Peringkat #1 & risiko tertinggi"),
                (t["amber_line"], "Persentase >= 9.0%"),
                (t["bar_muted"], "Persentase < 9.0%"),
            ],
            t,
            title="Arti Warna Peringkat",
        )

        st.markdown(
            '<div class="amber-callout">'
            '<b>Insight Operasional:</b> Kebon Jeruk (DKI5) dan Lubang Buaya (DKI4) menyumbang beban polusi tertinggi. '
            'Fokuskan simulasi peringatan dini pada periode kemarau (Mei-Oktober) saat indeks PM2.5 konsisten meningkat.'
            '</div>',
            unsafe_allow_html=True,
        )


def page_simulator(summary: dict, model, t: dict) -> None:
    """Page 2: Tactile Next-Day Risk Prediction Simulator."""
    st.markdown(
        '<div class="sec-head"><div><h3 class="sec-title">Simulator Peringatan Dini Hari Berikutnya (t+1)</h3>'
        '<p class="sec-sub">Uji skenario atau masukkan pembacaan polutan hari ini (t) dan kemarin (t-1) untuk memprediksi risiko udara besok.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    preset_choice = st.segmented_control(
        "Preset Skenario",
        options=list(SIMULATOR_PRESETS.keys()),
        default="Risiko Tinggi (Kemarau)",
    )
    active_preset = SIMULATOR_PRESETS.get(preset_choice or "Risiko Tinggi (Kemarau)")
    pkey = re.sub(r"\W+", "_", preset_choice or "high")

    stasiun_opts = list(SPKU_COORDS.keys())
    stasiun_idx = stasiun_opts.index(active_preset["stasiun"])

    with st.form("ispu_simulator_form"):
        c1, c2, c3, c4 = st.columns(4)
        stasiun_sel = c1.selectbox("Stasiun SPKU", stasiun_opts, index=stasiun_idx, key=f"st_{pkey}")
        bulan_sel = c1.slider("Bulan Observasi", 1, 12, active_preset["bulan"], key=f"bl_{pkey}")
        dow_sel = c1.selectbox(
            "Hari (0=Senin .. 6=Minggu)",
            list(range(7)),
            index=active_preset["dow"],
            key=f"dow_{pkey}",
        )
        unhealthy_today = c1.selectbox(
            "Status Hari Ini TIDAK SEHAT+?",
            [0, 1],
            index=active_preset["unhealthy_today"],
            format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
            key=f"uh_{pkey}",
        )

        pm10 = c2.number_input("PM10 Hari Ini (t)", 0.0, 300.0, active_preset["pm10"], key=f"pm10_{pkey}")
        pm25 = c2.number_input("PM2.5 Hari Ini (t)", 0.0, 300.0, active_preset["pm25"], key=f"pm25_{pkey}")
        so2 = c2.number_input("SO2 Hari Ini (t)", 0.0, 300.0, active_preset["so2"], key=f"so2_{pkey}")
        co = c2.number_input("CO Hari Ini (t)", 0.0, 300.0, active_preset["co"], key=f"co_{pkey}")

        o3 = c3.number_input("O3 Hari Ini (t)", 0.0, 300.0, active_preset["o3"], key=f"o3_{pkey}")
        no2 = c3.number_input("NO2 Hari Ini (t)", 0.0, 300.0, active_preset["no2"], key=f"no2_{pkey}")
        pm10_lag1 = c3.number_input("PM10 Kemarin (t-1)", 0.0, 300.0, active_preset["pm10_lag1"], key=f"pm10l_{pkey}")
        pm25_lag1 = c3.number_input("PM2.5 Kemarin (t-1)", 0.0, 300.0, active_preset["pm25_lag1"], key=f"pm25l_{pkey}")

        so2_lag1 = c4.number_input("SO2 Kemarin (t-1)", 0.0, 300.0, active_preset["so2_lag1"], key=f"so2l_{pkey}")
        co_lag1 = c4.number_input("CO Kemarin (t-1)", 0.0, 300.0, active_preset["co_lag1"], key=f"col_{pkey}")
        o3_lag1 = c4.number_input("O3 Kemarin (t-1)", 0.0, 300.0, active_preset["o3_lag1"], key=f"o3l_{pkey}")
        no2_lag1 = c4.number_input("NO2 Kemarin (t-1)", 0.0, 300.0, active_preset["no2_lag1"], key=f"no2l_{pkey}")

        st.form_submit_button("Hitung Prediksi Risiko Besok (t+1)", type="primary", use_container_width=True)

    today_vals = {
        "pm_sepuluh": pm10, "pm_duakomalima": pm25, "sulfur_dioksida": so2,
        "karbon_monoksida": co, "ozon": o3, "nitrogen_dioksida": no2,
    }
    lag1_vals = {
        "pm_sepuluh": pm10_lag1, "pm_duakomalima": pm25_lag1, "sulfur_dioksida": so2_lag1,
        "karbon_monoksida": co_lag1, "ozon": o3_lag1, "nitrogen_dioksida": no2_lag1,
    }
    feature_df = build_feature_row(stasiun_sel, bulan_sel, dow_sel, unhealthy_today, today_vals, lag1_vals)
    prob = float(model.predict_proba(feature_df)[0, 1])
    thresh = float(summary["optimal_threshold"])

    out_left, out_right = st.columns([1.15, 1])
    with out_left:
        if prob >= thresh:
            pill_cls, status_lbl = "pill-rose", "STATUS: WASPADA TIDAK SEHAT+"
            border_c = t["brand"]
            title_txt = f"Peringatan Dini Aktif ({prob * 100:.2f}%)"
            desc_txt = (
                f"Probabilitas risiko di <b>{stasiun_sel}</b> melampaui ambang batas optimal "
                f"(<span class='mono'>{thresh * 100:.2f}%</span>). Disarankan penerbitan imbauan masker N95/KF94 "
                f"serta pembatasan aktivitas luar ruang bagi kelompok rentan."
            )
        elif prob >= thresh * 0.8:
            pill_cls, status_lbl = "pill-amber", "STATUS: SIAGA MENDEKATI AMBANG"
            border_c = t["amber_line"]
            title_txt = f"Risiko Menengah ({prob * 100:.2f}%)"
            desc_txt = (
                f"Probabilitas di <b>{stasiun_sel}</b> mendekati ambang peringatan "
                f"(<span class='mono'>{thresh * 100:.2f}%</span>). Perlu pemantauan berkala pada tren PM2.5."
            )
        else:
            pill_cls, status_lbl = "pill-emerald", "STATUS: PRAKIRAAN AMAN"
            border_c = t["emerald_line"]
            title_txt = f"Kondisi Udara Aman ({prob * 100:.2f}%)"
            desc_txt = (
                f"Risiko kondisi <b>TIDAK SEHAT+</b> besok di <b>{stasiun_sel}</b> "
                f"berada di bawah ambang peringatan (<span class='mono'>{thresh * 100:.2f}%</span>)."
            )

        st.markdown(
            f'<div class="outcome-card" style="border-left: 4px solid {border_c};">'
            f'  <span class="pill {pill_cls}">{status_lbl}</span>'
            f'  <div class="outcome-title">{title_txt}</div>'
            f'  <p class="outcome-desc">{desc_txt}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="strip-card"><div class="strip-lbl">PROBABILITAS BESOK</div><div class="strip-val">{prob * 100:.2f}%</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="strip-card"><div class="strip-lbl">OPTIMAL THRESHOLD</div><div class="strip-val">{thresh * 100:.2f}%</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="strip-card"><div class="strip-lbl">DELTA PM2.5 (t - t-1)</div><div class="strip-val">{pm25 - pm25_lag1:+.1f}</div></div>', unsafe_allow_html=True)

    with out_right:
        with st.container(border=True):
            render_plot(build_risk_gauge(prob, thresh, t), t)


def page_audit_eda(df_raw: pd.DataFrame, summary: dict, t: dict) -> None:
    """Page 3: Data Quality Audit Table + Full Interactive EDA Charts."""
    st.markdown(
        '<div class="sec-head"><div><h3 class="sec-title">Audit Kualitas Data Mentah & Exploratory Data Analysis</h3>'
        '<p class="sec-sub">Inspeksi tabel missing value, inkonsistensi label mentah, serta eksplorasi interaktif antar-stasiun.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi_card("Baris Mentah", "Dataset Satu Data Jakarta", f"{summary['dataset']['raw_rows']:,}", "13 Kolom", "pill-zinc", "CSV", "Audit"), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Variasi Teks Stasiun", "Dinormalisasi saat cleaning", f"{summary['dataset']['station_variants_raw']} -> 5", "SPKU", "pill-blue", "Standar", "Audit"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Tanggal Tidak Valid", "Anomali 2025-09-31", f"{summary['dataset']['invalid_dates']}", "Dihapus", "pill-amber", "Date", "Audit"), unsafe_allow_html=True)
    k4.markdown(render_kpi_card("Baris Tanpa Pengukuran", "Kategori TIDAK ADA DATA", f"{summary['dataset']['tidak_ada_data_rows']}", "Anomali", "pill-rose", "Filter", "Audit"), unsafe_allow_html=True)

    st.markdown(
        f'<div class="amber-callout">'
        f'<b>Temuan Audit Data Leakage & Anomali:</b> Ditemukan <span class="mono">{summary["dataset"]["anom_baik_rows"]}</span> baris '
        f'berlabel <code>BAIK</code> dengan nilai <code>max &gt; 50</code> serta <span class="mono">{summary["dataset"]["anom_sedang_rows"]}</span> '
        f'baris <code>SEDANG</code> dengan <code>max &gt; 100</code>. Kolom <code>max</code> dan <code>parameter_pencemar_kritis</code> hari besok tidak digunakan sebagai fitur.'
        f'</div>',
        unsafe_allow_html=True,
    )

    col_tbl, col_raw = st.columns([1, 1.25])
    with col_tbl:
        st.markdown("**Audit Missing Values Dataset Mentah**")
        miss_rows = summary["dataset"]["missing_table"]
        trs = "".join(
            f"<tr><td><code>{r['Kolom']}</code></td><td class='mono'>{r['Tipe_Data']}</td>"
            f"<td class='num'>{r['Missing_NaN']}</td><td class='num'>{r['Persentase_Missing (%)']:.2f}%</td></tr>"
            for r in miss_rows
        )
        st.markdown(
            f'<div class="table-wrap"><table class="z-table"><thead><tr>'
            f'<th>Kolom</th><th>Tipe</th><th class="num">Missing</th><th class="num">Persen</th>'
            f'</tr></thead><tbody>{trs}</tbody></table></div>',
            unsafe_allow_html=True,
        )

    with col_raw:
        st.markdown("**Cuplikan Dataset Mentah (`FP-DM-D082-02-DATASET.csv`)**")
        preview_cols = ["periode_data", "tanggal", "stasiun", "pm_sepuluh", "pm_duakomalima", "max", "kategori"]
        sample_df = df_raw[preview_cols].head(12)
        head_cells = "".join(f"<th>{c}</th>" for c in preview_cols)
        body_rows = []
        for _, row in sample_df.iterrows():
            tds = []
            for c in preview_cols:
                val = row[c]
                if pd.isna(val):
                    tds.append("<td class='num'>-</td>")
                elif c in ("periode_data", "tanggal", "pm_sepuluh", "pm_duakomalima", "max"):
                    tds.append(f"<td class='num'>{int(val) if float(val).is_integer() else f'{val:.1f}'}</td>")
                else:
                    tds.append(f"<td>{val}</td>")
            body_rows.append(f"<tr>{''.join(tds)}</tr>")
        st.markdown(
            f'<div class="table-wrap"><table class="z-table" style="font-size:0.76rem;"><thead><tr>{head_cells}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown(
        '<div class="sec-head"><div><h3 class="sec-title">Eksplorasi Interaktif Kualitas Udara & Polutan (EDA)</h3>'
        '<p class="sec-sub">Seluruh grafik Exploratory Data Analysis dari laporan penelitian ditampilkan secara interaktif.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    df_valid = df_raw[
        df_raw["date"].notna() & (~df_raw["kategori"].isin(["TIDAK ADA DATA"])) & df_raw["kategori"].notna()
    ].copy()
    f1, f2 = st.columns(2)
    sel_st = f1.multiselect("Filter Stasiun SPKU", sorted(df_valid["stasiun_clean"].unique()), default=sorted(df_valid["stasiun_clean"].unique()))
    sel_yr = f2.multiselect("Filter Tahun", sorted(df_valid["tahun"].unique()), default=sorted(df_valid["tahun"].unique()))
    df_filt = df_valid[df_valid["stasiun_clean"].isin(sel_st) & df_valid["tahun"].isin(sel_yr)]

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Distribusi Kategori ISPU Mentah (3.501 Observasi)**")
        kat_cnt = df_raw["kategori"].fillna("NaN").value_counts().reset_index()
        kat_cnt.columns = ["Kategori", "Jumlah"]
        kat_colors = {
            "SEDANG": t["blue_line"],
            "BAIK": t["emerald_line"],
            "TIDAK SEHAT": t["brand"],
            "TIDAK ADA DATA": t["text_muted"],
            "SANGAT TIDAK SEHAT": "#FB7185",
            "NaN": t["bar_muted"],
        }
        fig_kat = go.Figure(
            go.Bar(
                x=kat_cnt["Kategori"],
                y=kat_cnt["Jumlah"],
                marker_color=[kat_colors.get(k, t["bar_muted"]) for k in kat_cnt["Kategori"]],
                text=[f"{v:,} ({v/len(df_raw)*100:.1f}%)" for v in kat_cnt["Jumlah"]],
                textposition="outside",
                textfont={"family": "JetBrains Mono, monospace", "size": 10, "color": t["text"]},
            )
        )
        fig_kat.update_layout(
            template=t["plotly_template"],
            paper_bgcolor=t["card_bg"],
            plot_bgcolor=t["card_bg"],
            height=330,
            margin=dict(l=12, r=12, t=26, b=36),
            xaxis={"showgrid": False, "tickangle": -15},
            yaxis={"title": "Jumlah Observasi", "range": [0, max(kat_cnt["Jumlah"]) * 1.26], "gridcolor": t["grid_color"]},
        )
        render_plot(fig_kat, t)
        render_legend_note(
            [
                (t["blue_line"], "SEDANG"),
                (t["emerald_line"], "BAIK"),
                (t["brand"], "TIDAK SEHAT"),
                ("#FB7185", "SANGAT TIDAK SEHAT"),
                (t["text_muted"], "TIDAK ADA DATA / NaN"),
            ],
            t,
        )

    with e2:
        st.markdown("**Parameter Pencemar Kritis Dominan (Terfilter)**")
        src_crit = df_filt if len(df_filt) > 0 else df_valid
        crit_cnt = src_crit["parameter_pencemar_kritis"].fillna("NaN").value_counts().reset_index()
        crit_cnt.columns = ["Parameter", "Jumlah"]
        fig_crit = go.Figure(
            go.Bar(
                x=crit_cnt["Parameter"],
                y=crit_cnt["Jumlah"],
                marker_color=[t["brand"] if i == 0 else t["bar_muted"] for i in range(len(crit_cnt))],
                text=[f"{v:,} ({v/len(src_crit)*100:.1f}%)" for v in crit_cnt["Jumlah"]],
                textposition="outside",
                textfont={"family": "JetBrains Mono, monospace", "size": 10, "color": t["text"]},
            )
        )
        fig_crit.update_layout(
            template=t["plotly_template"],
            paper_bgcolor=t["card_bg"],
            plot_bgcolor=t["card_bg"],
            height=330,
            margin=dict(l=12, r=12, t=26, b=36),
            xaxis={"showgrid": False},
            yaxis={"title": "Jumlah Hari", "range": [0, max(crit_cnt["Jumlah"]) * 1.26], "gridcolor": t["grid_color"]},
        )
        render_plot(fig_crit, t)
        render_legend_note(
            [
                (t["brand"], "Polutan kritis paling dominan (#1)"),
                (t["bar_muted"], "Polutan kritis lainnya"),
            ],
            t,
        )

    if len(df_filt) > 0:
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Persentase Hari TIDAK SEHAT+ per Stasiun SPKU**")
            st_df = (df_filt.groupby("stasiun_clean")["is_unhealthy"].mean() * 100).sort_values(ascending=True).reset_index()
            avg_dki = float(df_filt["is_unhealthy"].mean() * 100)
            fig_bar = go.Figure(
                go.Bar(
                    x=st_df["is_unhealthy"],
                    y=st_df["stasiun_clean"],
                    orientation="h",
                    marker_color=[t["brand"] if v >= 11 else t["bar_muted"] for v in st_df["is_unhealthy"]],
                    text=[f"{v:.2f}%" for v in st_df["is_unhealthy"]],
                    textposition="outside",
                    textfont={"family": "JetBrains Mono, monospace", "size": 11, "color": t["text"]},
                )
            )
            fig_bar.add_vline(
                x=avg_dki,
                line_dash="dot",
                line_color=t["amber_line"],
                annotation_text=f"Rata-rata DKI ({avg_dki:.2f}%)",
                annotation_position="bottom right",
                annotation_font={"color": t["amber_line"], "size": 10},
            )
            max_x = max(float(st_df["is_unhealthy"].max()) * 1.3, 5.0)
            fig_bar.update_layout(
                template=t["plotly_template"],
                paper_bgcolor=t["card_bg"],
                plot_bgcolor=t["card_bg"],
                height=340,
                margin=dict(l=12, r=24, t=16, b=24),
                xaxis={"title": "% Hari TIDAK SEHAT+", "range": [0, max_x], "gridcolor": t["grid_color"]},
                yaxis={"showgrid": False},
            )
            render_plot(fig_bar, t)
            render_legend_note(
                [
                    (t["brand"], "Stasiun risiko tinggi (>= 11%)"),
                    (t["bar_muted"], "Stasiun di bawah 11%"),
                    (t["amber_line"], f"Garis rata-rata DKI ({avg_dki:.2f}%)"),
                ],
                t,
            )

        with g2:
            trend_mode = st.segmented_control(
                "Metrik Tren Bulanan",
                options=["Proporsi TIDAK SEHAT+ (%)", "Rata-rata PM2.5"],
                default="Proporsi TIDAK SEHAT+ (%)",
            )
            if trend_mode == "Rata-rata PM2.5":
                render_plot(build_monthly_area_chart(df_filt, t), t)
            else:
                tr_df = (df_filt.groupby("periode_data")["is_unhealthy"].mean() * 100).sort_index().reset_index()
                tr_df["periode_str"] = tr_df["periode_data"].apply(lambda p: f"{int(p)//100}-{int(p)%100:02d}")
                fig_tr = go.Figure(
                    go.Scatter(
                        x=tr_df["periode_str"],
                        y=tr_df["is_unhealthy"],
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor="rgba(229, 25, 46, 0.14)",
                        line={"color": t["brand"], "width": 2.5},
                        marker={"size": 6, "color": t["card_bg"], "line": {"color": t["brand"], "width": 2}},
                        hovertemplate="Periode: %{x}<br>Hari TIDAK SEHAT+: %{y:.2f}%<extra></extra>",
                    )
                )
                fig_tr.update_layout(
                    template=t["plotly_template"],
                    paper_bgcolor=t["card_bg"],
                    plot_bgcolor=t["card_bg"],
                    height=295,
                    margin=dict(l=12, r=12, t=12, b=32),
                    xaxis={"type": "category", "tickangle": -40, "showgrid": False, "tickfont": {"family": "JetBrains Mono, monospace", "size": 10}},
                    yaxis={"title": "% Hari TIDAK SEHAT+", "gridcolor": t["grid_color"]},
                )
                render_plot(fig_tr, t)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Matriks Korelasi 6 Polutan & Status TIDAK SEHAT+**")
            corr_cols = [c for c, _ in POLLUTANT_LABELS] + ["is_unhealthy"]
            corr_labels = [lbl for _, lbl in POLLUTANT_LABELS] + ["TIDAK SEHAT+"]
            corr_mat = df_filt[corr_cols].corr().round(2)
            fig_corr = go.Figure(
                go.Heatmap(
                    z=corr_mat.values,
                    x=corr_labels,
                    y=corr_labels,
                    colorscale=[[0.0, t["heatmap_low"]], [0.5, t["heatmap_mid"]], [1.0, t["brand"]]],
                    zmin=-1.0,
                    zmax=1.0,
                    colorbar={"thickness": 10, "tickfont": {"size": 10, "color": t["text_sec"]}},
                )
            )
            corr_annots = []
            for yi, y_lbl in enumerate(corr_labels):
                for xi, x_lbl in enumerate(corr_labels):
                    val = float(corr_mat.values[yi, xi])
                    txt_col = "#FFFFFF" if (not t["is_light"] or abs(val) >= 0.45) else "#18181B"
                    corr_annots.append(
                        dict(
                            x=x_lbl,
                            y=y_lbl,
                            text=f"{val:.2f}",
                            showarrow=False,
                            font={"family": "JetBrains Mono, monospace", "size": 11, "color": txt_col},
                        )
                    )
            fig_corr.update_layout(
                template=t["plotly_template"],
                paper_bgcolor=t["card_bg"],
                plot_bgcolor=t["card_bg"],
                height=370,
                margin=dict(l=16, r=16, t=16, b=24),
                yaxis={"autorange": "reversed"},
                annotations=corr_annots,
            )
            render_plot(fig_corr, t)
            render_legend_note(
                [
                    (t["brand"], "Korelasi positif kuat (+1.0)"),
                    (t["heatmap_mid"], "Tidak berkorelasi (0.0)"),
                    (t["heatmap_low"], "Korelasi negatif (-1.0)"),
                ],
                t,
                title="Arti Warna Matriks",
            )

        with c_right:
            st.markdown("**Sebaran Indeks PM2.5 per Stasiun SPKU**")
            fig_box = go.Figure()
            for st_name in sorted(df_filt["stasiun_clean"].unique()):
                sub_vals = df_filt.loc[df_filt["stasiun_clean"] == st_name, "pm_duakomalima"].dropna()
                col_box = t["brand"] if "DKI5" in st_name or "DKI4" in st_name else t["bar_muted"]
                fig_box.add_trace(
                    go.Box(
                        y=sub_vals,
                        name=st_name.split()[0],
                        marker_color=col_box,
                        boxmean=True,
                        hoverinfo="y+name",
                    )
                )
            fig_box.add_hline(
                y=100,
                line_dash="dot",
                line_color=t["amber_line"],
                annotation_text="Batas Tidak Sehat (100)",
                annotation_font={"color": t["amber_line"], "size": 10},
            )
            fig_box.update_layout(
                template=t["plotly_template"],
                paper_bgcolor=t["card_bg"],
                plot_bgcolor=t["card_bg"],
                height=370,
                margin=dict(l=16, r=16, t=16, b=24),
                showlegend=False,
                yaxis={"title": "Indeks PM2.5", "gridcolor": t["grid_color"]},
                xaxis={"showgrid": False},
            )
            render_plot(fig_box, t)
            render_legend_note(
                [
                    (t["brand"], "Hotspot utama (DKI4 & DKI5)"),
                    (t["bar_muted"], "Stasiun lainnya (DKI1-DKI3)"),
                    (t["amber_line"], "Batas kategori TIDAK SEHAT (100)"),
                ],
                t,
            )


def page_evaluasi(df_raw: pd.DataFrame, summary: dict, model, t: dict) -> None:
    """Page 4: Model Comparison Tables + Interactive ROC, PR, Threshold & Confusion Matrix."""
    st.markdown(
        '<div class="sec-head"><div><h3 class="sec-title">Evaluasi & Perbandingan Model Klasifikasi</h3>'
        '<p class="sec-sub">Validasi silang 5-Fold StratifiedGroupKFold (per bulan) dan uji Out-of-Time pada Jul-Nov 2025 (N = 750).</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("**1. Perbandingan Model pada 5-Fold StratifiedGroupKFold**")
    cv_rows = "".join(
        f"<tr><td style='font-weight:600;'>{r['Model']}</td>"
        f"<td class='num'>{r['CV_ROC_AUC']:.4f} ± {r['CV_ROC_AUC_STD']:.4f}</td>"
        f"<td class='num'>{r['CV_PR_AUC']:.4f}</td>"
        f"<td class='num'>{r['CV_F1']:.4f}</td>"
        f"<td class='num'>{r['CV_Precision']:.4f}</td>"
        f"<td class='num'>{r['CV_Recall']:.4f}</td></tr>"
        for r in summary["cv_results"]
    )
    st.markdown(
        f'<div class="table-wrap"><table class="z-table"><thead><tr>'
        f'<th>Model</th><th class="num">ROC-AUC (Std)</th><th class="num">PR-AUC</th>'
        f'<th class="num">F1-Score</th><th class="num">Precision</th><th class="num">Recall</th>'
        f'</tr></thead><tbody>{cv_rows}</tbody></table></div>',
        unsafe_allow_html=True,
    )

    st.markdown("**2. Evaluasi Final pada Out-of-Time Test Set (Jul-Nov 2025, N = 750)**")
    test_rows = []
    for r in summary["test_results"]:
        is_best = "t=0.46" in r["Model"]
        badge = "<span class='pill pill-rose' style='margin-left:6px;'>Terbaik</span>" if is_best else ""
        w = min(100.0, r["ROC_AUC"] * 100.0)
        test_rows.append(
            f"<tr><td style='font-weight:600;'>{r['Model']}{badge}</td>"
            f"<td class='num'>{r['Threshold']:.4f}</td>"
            f"<td class='num'><div class='inline-bar-wrap'><span class='inline-track'><span class='inline-fill' style='width:{w:.1f}%;'></span></span><span>{r['ROC_AUC']:.4f}</span></div></td>"
            f"<td class='num'>{r['PR_AUC']:.4f}</td>"
            f"<td class='num'>{r['F1_Score']:.4f}</td>"
            f"<td class='num'>{r['Precision']:.4f}</td>"
            f"<td class='num'>{r['Recall']:.4f}</td>"
            f"<td class='num'>{r['Accuracy']:.4f}</td></tr>"
        )
    st.markdown(
        f'<div class="table-wrap"><table class="z-table"><thead><tr>'
        f'<th>Model</th><th class="num">Threshold</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th>'
        f'<th class="num">F1-Score</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Accuracy</th>'
        f'</tr></thead><tbody>{"".join(test_rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    render_legend_note(
        [
            (t["brand"], "Model terbaik terpilih (RF Tuned, t=0.4615) & bar proporsi ROC-AUC"),
            (t["track_bg"], "Skala maksimum ROC-AUC (1.0000)"),
        ],
        t,
        title="Arti Warna Tabel",
    )

    y_test, probs_test = compute_oot_evaluation(df_raw, model)
    fpr, tpr, _ = roc_curve(y_test, probs_test)
    roc_val = roc_auc_score(y_test, probs_test)
    prec_c, rec_c, _ = precision_recall_curve(y_test, probs_test)
    ap_val = average_precision_score(y_test, probs_test)
    baseline_pr = float(y_test.mean())

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("**Kurva ROC — Random Forest Tuned (Out-of-Time Test)**")
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"RF Tuned (AUC = {roc_val:.4f})",
                line={"color": t["brand"], "width": 2.8}, fill="tozeroy", fillcolor="rgba(229, 25, 46, 0.14)",
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline (0.5000)",
                line={"color": t["text_muted"], "dash": "dash", "width": 1.5},
            )
        )
        fig_roc.update_layout(
            template=t["plotly_template"], paper_bgcolor=t["card_bg"], plot_bgcolor=t["card_bg"],
            height=330, margin=dict(l=12, r=12, t=12, b=28),
            xaxis={"title": "False Positive Rate", "gridcolor": t["grid_color"]},
            yaxis={"title": "True Positive Rate (Recall)", "gridcolor": t["grid_color"]},
            legend={"x": 0.45, "y": 0.08},
        )
        render_plot(fig_roc, t)

    with r2:
        st.markdown("**Kurva Precision-Recall — Random Forest Tuned (Out-of-Time Test)**")
        fig_pr = go.Figure()
        fig_pr.add_trace(
            go.Scatter(
                x=rec_c, y=prec_c, mode="lines", name=f"RF Tuned (PR-AUC = {ap_val:.4f})",
                line={"color": t["emerald_line"], "width": 2.8}, fill="tozeroy", fillcolor="rgba(16, 185, 129, 0.12)",
            )
        )
        fig_pr.add_hline(
            y=baseline_pr, line_dash="dash", line_color=t["text_muted"],
            annotation_text=f"Baseline Positif ({baseline_pr:.4f})",
            annotation_font={"color": t["text_muted"], "size": 10},
        )
        fig_pr.update_layout(
            template=t["plotly_template"], paper_bgcolor=t["card_bg"], plot_bgcolor=t["card_bg"],
            height=330, margin=dict(l=12, r=12, t=12, b=28),
            xaxis={"title": "Recall", "gridcolor": t["grid_color"]},
            yaxis={"title": "Precision", "range": [0, 1.02], "gridcolor": t["grid_color"]},
            legend={"x": 0.45, "y": 0.92},
        )
        render_plot(fig_pr, t)

    st.divider()
    st.markdown("**Eksplorasi Threshold Interaktif & Confusion Matrix (Out-of-Time Test, N = 750)**")
    t_ctrl1, t_ctrl2 = st.columns([1.2, 2])
    with t_ctrl1:
        t_mode = st.segmented_control(
            "Acuan Threshold",
            options=["Optimal OOF (0.4615)", "Default (0.5000)", "Custom Slider"],
            default="Optimal OOF (0.4615)",
        )
    with t_ctrl2:
        if t_mode == "Optimal OOF (0.4615)":
            active_t = float(summary["optimal_threshold"])
        elif t_mode == "Default (0.5000)":
            active_t = 0.5000
        else:
            active_t = st.slider("Geser Threshold Klasifikasi", 0.15, 0.85, float(summary["optimal_threshold"]), 0.005)

    preds_t = (probs_test >= active_t).astype(int)
    cm_live = confusion_matrix(y_test, preds_t)
    f1_live = f1_score(y_test, preds_t, zero_division=0)
    prec_live = precision_score(y_test, preds_t, zero_division=0)
    rec_live = recall_score(y_test, preds_t, zero_division=0)
    acc_live = accuracy_score(y_test, preds_t)

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="strip-card"><div class="strip-lbl">F1-SCORE (t={active_t:.4f})</div><div class="strip-val">{f1_live:.4f}</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="strip-card"><div class="strip-lbl">PRECISION</div><div class="strip-val">{prec_live:.4f}</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="strip-card"><div class="strip-lbl">RECALL (SENSITIVITAS)</div><div class="strip-val">{rec_live:.4f}</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="strip-card"><div class="strip-lbl">ACCURACY</div><div class="strip-val">{acc_live:.4f}</div></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Confusion Matrix Dinamis (Threshold = `{active_t:.4f}`)**")
        render_plot(build_confusion_matrix_fig(cm_live, t), t)
        render_legend_note(
            [
                (t["brand"], "Intensitas sel tinggi (jumlah observasi terbanyak)"),
                (t["zero_bg"], "Intensitas sel rendah (jumlah observasi lebih sedikit)"),
                (t["emerald_line"], "TN & TP = Prediksi tepat | FP & FN = Misklasifikasi"),
            ],
            t,
            title="Arti Warna Matriks",
        )

    with c2:
        st.markdown("**Kurva Sensitivitas F1, Precision & Recall vs Threshold**")
        ts = np.linspace(0.15, 0.85, 71)
        f1s = [f1_score(y_test, (probs_test >= v).astype(int), zero_division=0) for v in ts]
        precs = [precision_score(y_test, (probs_test >= v).astype(int), zero_division=0) for v in ts]
        recs = [recall_score(y_test, (probs_test >= v).astype(int), zero_division=0) for v in ts]

        fig_th = go.Figure()
        fig_th.add_trace(go.Scatter(x=ts, y=f1s, mode="lines", name="F1-Score", line={"color": t["brand"], "width": 2.8}))
        fig_th.add_trace(go.Scatter(x=ts, y=recs, mode="lines", name="Recall", line={"color": t["emerald_line"], "width": 2}))
        fig_th.add_trace(go.Scatter(x=ts, y=precs, mode="lines", name="Precision", line={"color": t["blue_line"], "width": 2}))
        fig_th.add_trace(
            go.Scatter(
                x=[active_t, active_t],
                y=[0, 1.02],
                mode="lines",
                name=f"Aktif ({active_t:.4f})",
                line={"color": t["text_hero"], "width": 2, "dash": "dash"},
            )
        )
        fig_th.update_layout(
            template=t["plotly_template"],
            paper_bgcolor=t["card_bg"],
            plot_bgcolor=t["card_bg"],
            height=330,
            margin=dict(l=12, r=12, t=16, b=28),
            xaxis={"title": "Threshold Klasifikasi", "gridcolor": t["grid_color"]},
            yaxis={"title": "Skor Metrik", "range": [0, 1.02], "gridcolor": t["grid_color"]},
            legend={"orientation": "h", "y": 1.08},
        )
        render_plot(fig_th, t, key=f"th_curve_{active_t:.4f}_{t['is_light']}")

    st.markdown("**Perbandingan ROC-AUC & PR-AUC Seluruh Model (Out-of-Time Test)**")
    tdf = pd.DataFrame(summary["test_results"])
    fig_auc = go.Figure()
    fig_auc.add_trace(go.Bar(name="ROC-AUC", x=tdf["Model"], y=tdf["ROC_AUC"], marker_color=t["brand"]))
    fig_auc.add_trace(go.Bar(name="PR-AUC", x=tdf["Model"], y=tdf["PR_AUC"], marker_color=t["bar_muted"]))
    fig_auc.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["card_bg"],
        plot_bgcolor=t["card_bg"],
        barmode="group",
        height=310,
        margin=dict(l=12, r=12, t=12, b=65),
        xaxis={"tickangle": -15, "showgrid": False},
        yaxis={"range": [0, 1.0], "gridcolor": t["grid_color"]},
    )
    render_plot(fig_auc, t)


def page_interpretasi(summary: dict, t: dict) -> None:
    """Page 5: Feature Importance & Operational Decile Lift."""
    st.markdown(
        '<div class="sec-head"><div><h3 class="sec-title">Interpretasi Fitur & Efektivitas Peringatan Dini</h3>'
        '<p class="sec-sub">Permutation Feature Importance serta analisis Decile Lift & Cumulative Gain pada Out-of-Time Test Set.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.05, 1])
    top_feats = pd.DataFrame(summary["top_features"]).head(15)
    with c1:
        st.markdown("**Top 15 Permutation Feature Importance**")
        f_plot = top_feats.iloc[::-1]
        fig_fi = go.Figure(
            go.Bar(
                x=f_plot["Importance_Mean"],
                y=f_plot["Fitur"],
                orientation="h",
                marker_color=[t["brand"] if i >= len(f_plot) - 3 else t["bar_muted"] for i in range(len(f_plot))],
                text=[f"{v:.4f}" for v in f_plot["Importance_Mean"]],
                textposition="outside",
                textfont={"family": "JetBrains Mono, monospace", "size": 10, "color": t["text"]},
            )
        )
        max_fi = max(float(f_plot["Importance_Mean"].max()) * 1.25, 0.01)
        fig_fi.update_layout(
            template=t["plotly_template"],
            paper_bgcolor=t["card_bg"],
            plot_bgcolor=t["card_bg"],
            height=400,
            margin=dict(l=10, r=24, t=12, b=24),
            xaxis={"title": "Penurunan Mean ROC-AUC", "range": [0, max_fi], "gridcolor": t["grid_color"]},
            yaxis={"showgrid": False, "tickfont": {"family": "JetBrains Mono, monospace", "size": 11}},
        )
        render_plot(fig_fi, t)
        render_legend_note(
            [
                (t["brand"], "3 fitur paling dominan mempengaruhi prediksi"),
                (t["bar_muted"], "Fitur kontributor lainnya"),
            ],
            t,
        )

    with c2:
        st.markdown("**Cumulative Gain & Decile Lift Peringatan Dini**")
        dl_df = pd.DataFrame(summary["decile_lift"])
        fig_lift = go.Figure()
        fig_lift.add_trace(
            go.Bar(
                name="Lift (x)",
                x=dl_df["decile"],
                y=dl_df["Lift"],
                marker_color=[t["brand"] if v >= 1.5 else t["bar_muted"] for v in dl_df["Lift"]],
            )
        )
        fig_lift.add_trace(
            go.Scatter(
                name="Cumulative Gain (%)",
                x=dl_df["decile"],
                y=dl_df["Cum_Gain (%)"],
                yaxis="y2",
                mode="lines+markers",
                line={"color": t["emerald_line"], "width": 2.5},
                marker={"size": 6},
            )
        )
        fig_lift.update_layout(
            template=t["plotly_template"],
            paper_bgcolor=t["card_bg"],
            plot_bgcolor=t["card_bg"],
            height=400,
            margin=dict(l=12, r=12, t=12, b=24),
            xaxis={"showgrid": False},
            yaxis={"title": "Lift", "gridcolor": t["grid_color"]},
            yaxis2={"title": "Cum. Gain (%)", "overlaying": "y", "side": "right", "range": [0, 108], "showgrid": False, "tickfont": {"color": t["text_sec"]}, "title_font": {"color": t["text"]}},
            legend={"orientation": "h", "y": 1.08},
        )
        render_plot(fig_lift, t)
        render_legend_note(
            [
                (t["brand"], "Desil prioritas tinggi (Lift >= 1.5x)"),
                (t["bar_muted"], "Desil lainnya (Lift < 1.5x)"),
                (t["emerald_line"], "Garis Cumulative Gain (%)"),
            ],
            t,
        )

    st.markdown("**Tabel Decile Lift & Cumulative Gain (D1 - D10)**")
    max_lift = max(r["Lift"] for r in summary["decile_lift"]) or 1.0
    lift_rows = []
    for r in summary["decile_lift"]:
        w = min(100.0, (r["Lift"] / max_lift) * 100.0)
        lift_rows.append(
            f"<tr><td><span class='code-red'>{r['decile']}</span></td>"
            f"<td class='num'>{r['Total_Hari_Stasiun']}</td>"
            f"<td class='num'>{r['Hari_Tidak_Sehat']}</td>"
            f"<td class='num'>{r['Proporsi_Tidak_Sehat (%)']:.2f}%</td>"
            f"<td class='num'>{r['Cum_Gain (%)']:.2f}%</td>"
            f"<td class='num'><div class='inline-bar-wrap'><span class='inline-track'><span class='inline-fill' style='width:{w:.1f}%;'></span></span><span>{r['Lift']:.2f}x</span></div></td></tr>"
        )
    st.markdown(
        f'<div class="table-wrap"><table class="z-table"><thead><tr>'
        f'<th>Desil</th><th class="num">Total Hari-Stasiun</th><th class="num">Hari TIDAK SEHAT+</th>'
        f'<th class="num">Proporsi</th><th class="num">Cum. Gain</th><th class="num">Lift</th>'
        f'</tr></thead><tbody>{"".join(lift_rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    render_legend_note(
        [
            (t["brand"], "Kode Desil (D1 risiko tertinggi -> D10 terendah) & proporsi kekuatan Lift"),
            (t["track_bg"], "Skala relatif terhadap Lift maksimum (3.59x)"),
        ],
        t,
        title="Arti Warna Tabel",
    )


def main() -> None:
    if not os.path.exists(SUMMARY_PATH) or not os.path.exists(MODEL_PATH):
        st.error("Artefak model belum ditemukan. Jalankan notebook `FP-DM-D082-02-KODEPROGRAM.ipynb` terlebih dahulu.")
        st.stop()

    df_raw = load_raw_data()
    summary = load_summary()
    model = load_model()

    with st.sidebar:
        theme_mode = st.segmented_control(
            "Tema Tampilan",
            options=["Gelap", "Terang"],
            default="Gelap",
            key="ui_theme_mode",
        ) or "Gelap"
        t = get_theme(theme_mode)
        inject_custom_css(t)

        st.markdown(
            """
            <div class="brand-row" style="margin-top:0.75rem;">
                <div class="brand-mark">ISPU</div>
                <div>
                    <div class="brand-name">Jakarta <span>EarlyWarn</span></div>
                    <div class="brand-sub">CRISP-DM · DLH DKI Jakarta</div>
                </div>
            </div>
            <div class="nav-section-lbl">Navigasi Modul</div>
            """,
            unsafe_allow_html=True,
        )
        active_page = st.radio("Navigasi", NAV_PAGES, index=0, label_visibility="collapsed")

        st.markdown(
            f"""
            <div class="sidebar-promo">
                <div class="sidebar-promo-tag">Data Riil Resmi</div>
                <div class="sidebar-promo-title">Satu Data Jakarta</div>
                <div class="sidebar-promo-copy">
                    Model Random Forest terkalibrasi untuk prediksi risiko kualitas udara hari berikutnya (t+1) bebas data leakage.
                </div>
                <div class="sidebar-promo-stat">
                    <span>OOF Threshold</span>
                    <span class="mono"><b>{summary['optimal_threshold']:.4f}</b></span>
                </div>
                <div class="sidebar-promo-stat" style="border-top:none; padding-top:0.25rem;">
                    <span>Out-of-Time Test</span>
                    <span class="mono"><b>{summary['dataset']['test_rows']} obs</b></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_topbar(active_page, summary, t)

    if active_page == "Ringkasan & Peta":
        page_ringkasan(df_raw, summary, t)
    elif active_page == "Simulator Prediksi":
        page_simulator(summary, model, t)
    elif active_page == "Audit Data & EDA":
        page_audit_eda(df_raw, summary, t)
    elif active_page == "Evaluasi Model":
        page_evaluasi(df_raw, summary, model, t)
    else:
        page_interpretasi(summary, t)


if __name__ == "__main__":
    main()
