"""XplainRansom hXAI desktop dashboard — Streamlit entry point.

Upload the *processed numeric* RADAR test CSV, not raw Sysmon logs.
Keep this file beside radar_ui.py and launcher.py.
"""
from pathlib import Path
import hashlib
import base64
from html import escape
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay, matthews_corrcoef,
)
from sklearn.inspection import permutation_importance

st.set_page_config(
    page_title="XplainRansom | hXAI Security Analytics",
    page_icon="🔐", layout="wide", initial_sidebar_state="expanded",
)
from radar_ui import (
    ACCENT_CYAN, ACCENT_BLUE, ACCENT_VIOLET, ACCENT_TEAL, BORDER_LIGHT, DANGER, SAFE, WARN, TEXT_MUTED,
    PLOTLY_LAYOUT, inject_css, style_fig, panel_title, metric_card,
    analytics_metric_card,
    compact_upload_after_selection, donut_figure, confidence_figure, render_light_chart,
)

inject_css()

# ============================================================
# XPLAINRANSOM BRAND IDENTITY
# ============================================================
# The approved laptop-and-ransom-lock logo is embedded directly.
# No image asset, internet connection or new package is required.
_XPLAIN_LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
<path d="M12 53 V18 H32 M68 18 H88 V53 M12 67 V77 H88 V67"
      fill="none" stroke="#93B9EF" stroke-width="5" stroke-linecap="round"/>
<path d="M6 83 H94 Q92 93 82 93 H18 Q8 93 6 83Z" fill="#93B9EF"/>
<path d="M39 38 V28 A11 11 0 0 1 61 28 V38" fill="none"
      stroke="#38BDF8" stroke-width="6"/>
<rect x="32" y="38" width="36" height="35" rx="5" fill="#2563EB"/>
<path d="M7 46 H22 M13 60 H26 M78 46 H93 M74 60 H87" fill="none"
      stroke="#38BDF8" stroke-width="5" stroke-linecap="round"/>
<text x="50" y="63" font-family="Arial, sans-serif" font-size="26"
      font-weight="bold" text-anchor="middle" fill="#FFFFFF">$</text>
</svg>"""
_XPLAIN_LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(
    _XPLAIN_LOGO_SVG.encode("utf-8")
).decode("ascii")
_XPLAIN_NAME = '<span class="xr-name-first">Xplain</span><span class="xr-name-last">Ransom</span>'
_XPLAIN_SUBTITLE = "Hybrid Explainable AI for Ransomware Detection"

st.markdown(
    """
    <style>
    /* Scope all changes to the new branding, without affecting charts,
       sidebar controls, dataset upload or other dashboard content. */
    /* Move the main content closer to the top. The native toolbar is
       still present, so its sidebar reopen button remains functional.
       A transparent native header prevents it masking the raised banner. */
    [data-testid="stMainBlockContainer"],
    section[data-testid="stMain"] .block-container {
        padding-top: 1.15rem !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        box-shadow: none !important;
    }
    .xr-brand-header {
        padding-top: 15px !important;
        padding-bottom: 15px !important;
    }
    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"],
        section[data-testid="stMain"] .block-container {
            padding-top: 2.15rem !important;
        }
    }
    .xr-brand-header .ops-header-left {
        flex: 1 1 350px; min-width: 0; gap: 16px;
    }
    .xr-logo {
        display: block !important;
        flex: 0 0 auto;
        object-fit: contain;
        margin: 0 !important;
        padding: 0 !important;
        border: none !important;
        background: transparent !important;
        border-radius: 0 !important;
    }
    .xr-brand-header .xr-logo {width: 66px; height: 66px;}
    .xr-brand-sidebar .xr-logo {width: 52px; height: 52px;}
    .xr-brand-header .xr-brand-copy, .xr-brand-sidebar .xr-brand-copy {
        flex: 1; min-width: 0;
    }
    .xr-brand-header .ops-title {
        font-size: 26px; line-height: 1.16; font-weight: 750; letter-spacing: -0.035em;
    }
    .xr-brand-sidebar {
        padding: 10px 4px 19px; gap: 11px; align-items: center;
    }
    .xr-brand-sidebar .sidebar-brand-title {
        font-size: 20px; font-weight: 800; line-height: 1.2; letter-spacing: -0.035em;
        overflow-wrap: anywhere;
    }
    .xr-name-first {color: #38BDF8 !important;}
    .xr-name-last {color: #FFFFFF !important;}
    .xr-brand-header .ops-subtitle, .xr-brand-sidebar .sidebar-brand-sub {
        color: #B5C9E2 !important; line-height: 1.5; margin-top: 5px;
        white-space: normal; overflow-wrap: break-word;
    }
    .xr-brand-header .ops-subtitle {font-size: 13px;}
    .xr-brand-sidebar .sidebar-brand-sub {font-size: 11.5px;}
    .xr-brand-header .ops-header-badges {
        flex: 0 1 auto; justify-content: flex-end;
    }
    @media (max-width: 700px) {
        .xr-brand-header .ops-header-left {flex-basis: 100%; gap: 12px;}
        .xr-brand-header .xr-logo {width: 54px; height: 54px;}
        .xr-brand-header .ops-title {font-size: 22px;}
        .xr-brand-header .ops-header-badges {justify-content: flex-start;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_header(model_name="RANDOM FOREST"):
    st.markdown(
        f'<div class="ops-header xr-brand-header"><div class="ops-header-left">'
        f'<img class="xr-logo" src="{_XPLAIN_LOGO_URI}" alt="">'
        f'<div class="xr-brand-copy"><div class="ops-title">{_XPLAIN_NAME}</div>'
        f'<div class="ops-subtitle">{_XPLAIN_SUBTITLE}</div></div></div>'
        f'<div class="ops-header-badges">'
        f'<span class="ops-badge">{escape(model_name)}</span>'
        f'<span class="ops-badge ops-badge-status">'
        f'<span class="ops-live-dot"></span>Models ready</span></div></div>',
        unsafe_allow_html=True,
    )


def render_sidebar_header():
    st.markdown(
        f'<div class="sidebar-brand xr-brand-sidebar">'
        f'<img class="xr-logo" src="{_XPLAIN_LOGO_URI}" alt="">'
        f'<div class="xr-brand-copy"><div class="sidebar-brand-title">{_XPLAIN_NAME}</div>'
        f'<div class="sidebar-brand-sub">{_XPLAIN_SUBTITLE}</div></div></div>'
        '<div class="nav-section-label">Research Modules</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# XPLAINRANSOM SIDEBAR NAVIGATION
# ============================================================
# Native Streamlit buttons retain keyboard access and rerun behaviour.
# A separate session state key keeps the selected module on each rerun.
_XR_NAV_MODULES = (
    ("overview", "Overview", ":material/dashboard:", "📊  Overview"),
    ("detection", "Detection Analytics", ":material/analytics:", "🎯  Detection Analytics"),
    ("xai", "XAI Analysis", ":material/psychology:", "🧠  XAI Analysis"),
    ("emtvr", "EMTVR Analysis", ":material/account_tree:", "🏆  EMTVR Analysis"),
    ("comparison", "Model Comparison", ":material/compare_arrows:", "📈  Model Comparison"),
)
_XR_NAV_STATE = "xplainransom_selected_module"

st.markdown(
    """
    <style>
    /* These button rules are scoped to the sidebar; action buttons on
       XAI, dataset upload, export and other pages remain unchanged. */
    [data-testid="stSidebar"] .nav-section-label {
        font-size: 12px !important;
        letter-spacing: .09em;
        margin: 0 0 8px 4px;
        font-weight: 750;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) {
        width: 100% !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button {
        box-sizing: border-box;
        display: flex !important;
        width: 100% !important;
        min-height: 46px;
        padding: 9px 13px !important;
        border: 1px solid transparent !important;
        border-radius: 11px !important;
        justify-content: flex-start !important;
        align-items: center !important;
        gap: 10px !important;
        background: transparent !important;
        color: #E3EDFC !important;
        box-shadow: none !important;
        text-align: left !important;
        transition: background .15s ease, border-color .15s ease;
    }
    /* Streamlit centers icon + label inside an internal flex wrapper.
       Left-align that wrapper as well as the outer button. Text-bearing
       wrappers are expanded; the icon itself keeps its fixed width. */
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button > :is(div, span):has(p) {
        display: flex !important;
        flex: 1 1 auto !important;
        width: 100% !important;
        min-width: 0 !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 10px !important;
        text-align: left !important;
        margin: 0 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button
    :is(div, span):has(p) {
        justify-content: flex-start !important;
        text-align: left !important;
        min-width: 0 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button
    [data-testid="stMarkdownContainer"] {
        text-align: left !important;
        justify-content: flex-start !important;
        flex: 1 1 auto !important;
        min-width: 0 !important;
        width: auto !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button
    p:has([data-testid="stIconMaterial"]) {
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        gap: 10px !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button p {
        font-size: 15px !important;
        font-weight: 550 !important;
        line-height: 1.35 !important;
        letter-spacing: -.015em;
        text-align: left !important;
        white-space: normal !important;
        color: #E3EDFC !important;
        margin: 0 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button
    :is([data-testid="stIconMaterial"], .material-symbols-rounded, .material-symbols-outlined) {
        font-size: 22px !important;
        line-height: 1 !important;
        color: #8DC9F5 !important;
        flex: 0 0 22px !important;
        width: 22px !important;
        min-width: 22px !important;
        text-align: center !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button:hover {
        background: #1C3050 !important;
        border-color: #344C70 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) >
    button:is([kind="primary"], [data-testid="stBaseButton-primary"]) {
        background: linear-gradient(110deg, #203B5B 0%, #26304F 100%) !important;
        border-color: #3D618B !important;
        box-shadow: inset 3px 0 0 #38BDF8 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) >
    button:is([kind="primary"], [data-testid="stBaseButton-primary"]) p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) >
    button:is([kind="primary"], [data-testid="stBaseButton-primary"])
    :is([data-testid="stIconMaterial"], .material-symbols-rounded, .material-symbols-outlined) {
        color: #38BDF8 !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button:focus:not(:focus-visible) {
        outline: none !important;
    }
    [data-testid="stSidebar"] :is([data-testid="stButton"], .stButton) > button:focus-visible {
        outline: 2px solid #7DD3FC !important;
        outline-offset: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_sidebar_navigation():
    valid_routes = {route for _, _, _, route in _XR_NAV_MODULES}
    if st.session_state.get(_XR_NAV_STATE) not in valid_routes:
        st.session_state[_XR_NAV_STATE] = _XR_NAV_MODULES[0][3]

    def select_module(route):
        st.session_state[_XR_NAV_STATE] = route

    active = st.session_state[_XR_NAV_STATE]
    for key, label, icon, route in _XR_NAV_MODULES:
        st.button(
            label,
            icon=icon,
            key=f"xr_nav_{key}",
            type="primary" if active == route else "secondary",
            use_container_width=True,
            on_click=select_module,
            args=(route,),
        )
    return st.session_state[_XR_NAV_STATE]


# ============================================================
# SOLID-COLOUR DETECTION OVERVIEW CARDS
# ============================================================
# Embedded line icons match the navigation and do not need external assets.
_XR_OVERVIEW_ICONS = {
    "events": '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h5"/>',
    "ransomware": '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/><circle cx="12" cy="14" r=".6"/>',
    "goodware": '<path d="M12 2.5 20 6v6c0 4.6-3.5 7.7-8 9.5C7.5 19.7 4 16.6 4 12V6l8-3.5Z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "features": '<path d="M4 7h16M4 12h16M4 17h16"/><circle cx="9" cy="7" r="2" fill="white" stroke="none"/><circle cx="15" cy="12" r="2" fill="white" stroke="none"/><circle cx="7" cy="17" r="2" fill="white" stroke="none"/>',
}
_XR_OVERVIEW_CSS = """
<style>
.xr-overview-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 195px), 1fr));
    gap: 16px;
    width: 100%;
    margin: 4px 0 15px;
    box-sizing: border-box;
}
.xr-overview-card {
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-width: 0;
    min-height: 160px;
    padding: 18px 19px;
    background: var(--xr-solid);
    border: 1px solid rgba(255, 255, 255, .19);
    border-radius: 13px;
    box-shadow: 0 5px 14px rgba(0, 0, 0, .16);
    color: #FFFFFF;
}
.xr-overview-card.events { --xr-solid: #1555D5; }
.xr-overview-card.ransomware { --xr-solid: #C92F53; }
.xr-overview-card.goodware { --xr-solid: #087B54; }
.xr-overview-card.features { --xr-solid: #6D45CB; }
.xr-overview-top {
    min-height: 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 9px;
}
.xr-overview-label {
    color: #FFFFFF !important;
    font-size: 11.5px;
    font-weight: 700;
    line-height: 1.4;
    letter-spacing: .035em;
    min-width: 0;
    overflow-wrap: break-word;
}
.xr-overview-icon-box {
    flex: 0 0 36px;
    width: 36px;
    height: 36px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    background: rgba(0, 0, 0, .14);
}
.xr-overview-icon-box img {
    display: block !important;
    width: 23px !important;
    height: 23px !important;
    margin: 0 !important;
    object-fit: contain;
}
.xr-overview-value {
    color: #FFFFFF !important;
    margin: 10px 0 10px;
    font-size: clamp(28px, 2.2vw, 35px);
    font-weight: 780;
    font-variant-numeric: tabular-nums;
    letter-spacing: -.045em;
    line-height: 1.12;
    overflow-wrap: anywhere;
}
.xr-overview-sub {
    color: #FFFFFF !important;
    align-self: flex-start;
    display: inline-block;
    padding: 5px 8px;
    background: rgba(0, 0, 0, .14);
    border-radius: 6px;
    font-size: 11.5px;
    line-height: 1.4;
    font-weight: 550;
}
@media (max-width: 700px) {
    .xr-overview-grid { gap: 12px; }
    .xr-overview-card { padding: 15px; min-height: 148px; }
}
</style>
"""


def render_solid_overview_cards(cards):
    """Render the actual computed KPI values in solid, responsive cards."""
    items = []
    for variant, label, value, sub in cards:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            'fill="none" stroke="white" stroke-width="1.7" stroke-linecap="round" '
            'stroke-linejoin="round">' + _XR_OVERVIEW_ICONS[variant] + '</svg>'
        )
        uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
        items.append(
            f'<div class="xr-overview-card {variant}" role="listitem">'
            f'<div class="xr-overview-top"><div class="xr-overview-label">{escape(label)}</div>'
            f'<div class="xr-overview-icon-box"><img src="{uri}" alt=""></div></div>'
            f'<div class="xr-overview-value">{escape(str(value))}</div>'
            f'<div class="xr-overview-sub">{escape(sub)}</div></div>'
        )
    st.markdown(
        _XR_OVERVIEW_CSS + '<div class="xr-overview-grid" role="list">'
        + "".join(items) + '</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# XPLAINRANSOM FUTURISTIC OVERVIEW CHARTS
# ============================================================
# The rings outside and inside the donut are neutral visual guides only.
# The coloured data ring and every histogram bar use the actual predictions.
_XR_CHART_BG = "#101B30"
_XR_CHART_GRID = "#263A55"
_XR_CHART_TEXT = "#EBF4FF"
_XR_CHART_MUTED = "#B6C7DD"
_XR_CHART_SAFE = "#12D99A"
_XR_CHART_DANGER = "#FF5279"
_XR_CHART_CYAN = "#35BFFF"
_XR_CHART_THRESHOLD = "#FFC15A"


def xr_chart_layout(height=350, **overrides):
    layout = dict(
        template="plotly_dark",
        height=height,
        paper_bgcolor=_XR_CHART_BG,
        plot_bgcolor=_XR_CHART_BG,
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=_XR_CHART_TEXT, size=12),
        hoverlabel=dict(bgcolor="#172943", bordercolor="#426689",
                        font=dict(color="#FFFFFF", size=12)),
        margin=dict(l=48, r=16, t=36, b=56),
    )
    layout.update(overrides)
    return layout


def xr_donut_figure(goodware, ransomware, height=350):
    total = int(goodware) + int(ransomware)
    pct = 100 * ransomware / total if total else 0.0
    fig = go.Figure()

    # Thin neutral tracks are decorative circles, deliberately excluded from
    # the legend and hover data. Only the middle ring carries class values.
    for inset, hole, color in ((0.015, 0.974, "#375779"),
                               (0.235, 0.977, "#284663")):
        fig.add_trace(go.Pie(
            values=[1], labels=[""], hole=hole, sort=False,
            domain=dict(x=[inset, 1-inset], y=[inset, 1-inset]),
            marker=dict(colors=[color], line=dict(width=0)),
            showlegend=False, textinfo="none", hoverinfo="skip",
        ))

    fig.add_trace(go.Pie(
        labels=["Goodware", "Ransomware"],
        values=[int(goodware), int(ransomware)],
        hole=0.68, sort=False, direction="clockwise", rotation=0,
        domain=dict(x=[0.075, 0.925], y=[0.075, 0.925]),
        marker=dict(
            colors=[_XR_CHART_SAFE, _XR_CHART_DANGER],
            line=dict(color=_XR_CHART_BG, width=3),
        ),
        textinfo="none", showlegend=True,
        hovertemplate="<b>%{label}</b><br>Events: %{value:,d}<br>Share: %{percent:.2%}<extra></extra>",
    ))
    fig.update_layout(**xr_chart_layout(
        height,
        margin=dict(l=15, r=15, t=15, b=49),
        legend=dict(
            orientation="h", x=0.5, xanchor="center", y=-0.045, yanchor="top",
            font=dict(color=_XR_CHART_TEXT, size=12),
            itemclick=False, itemdoubleclick=False,
            bgcolor="rgba(0,0,0,0)",
        ),
        annotations=[
            dict(
                text=f"<b>{pct:.1f}%</b>",
                x=0.5, y=0.54, xanchor="center", yanchor="middle",
                xref="paper", yref="paper", showarrow=False,
                font=dict(size=36, color=_XR_CHART_DANGER),
            ),
            dict(
                text="RANSOMWARE",
                x=0.5, y=0.43, xanchor="center", yanchor="middle",
                xref="paper", yref="paper", showarrow=False,
                font=dict(size=11, color=_XR_CHART_MUTED),
            ),
        ],
    ))
    return fig


def xr_probability_figure(probabilities, threshold=0.5, height=350):
    # Use 30 probability intervals with an exact split at the deployed
    # threshold. Each event belongs to one bar. The model predicts ransomware
    # only when p > threshold (strictly greater), including at bin boundaries.
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    threshold = float(threshold)
    if not 0 < threshold < 1:
        raise ValueError("Decision threshold must be between 0 and 1.")
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Model probabilities must be finite and between 0 and 1.")

    edges = np.linspace(0.0, 1.0, 31)
    # Reuse an existing interior edge when it matches the threshold.
    # Never overwrite 0 or 1 (even for thresholds extremely near them).
    matching = np.flatnonzero(np.isclose(edges[1:-1], threshold, atol=1e-12, rtol=0)) + 1
    if matching.size:
        edges[matching[0]] = threshold
    else:
        edges = np.sort(np.append(edges, threshold))

    fig = go.Figure()
    for name, samples, bins, fill, outline in (
        ("Predicted goodware", p[p <= threshold], edges[edges <= threshold],
         _XR_CHART_CYAN, "#86D7FF"),
        ("Predicted ransomware", p[p > threshold], edges[edges >= threshold],
         _XR_CHART_DANGER, "#FF91AA"),
    ):
        counts, bounds = np.histogram(samples, bins=bins)
        widths = np.diff(bounds)
        fig.add_trace(go.Bar(
            name=name,
            x=(bounds[:-1] + bounds[1:]) / 2,
            y=counts,
            width=widths * 0.84,
            customdata=np.column_stack([bounds[:-1], bounds[1:]]),
            marker=dict(color=fill, line=dict(color=outline, width=0.7)),
            hovertemplate=(
                "<b>" + name + "</b><br>"
                "Probability: %{customdata[0]:.3f} – %{customdata[1]:.3f}"
                "<br>Events: %{y:,d}<extra></extra>"
            ),
        ))

    fig.add_vrect(x0=0, x1=threshold, layer="below", line_width=0,
                  fillcolor="rgba(53,191,255,0.045)")
    fig.add_vrect(x0=threshold, x1=1, layer="below", line_width=0,
                  fillcolor="rgba(255,82,121,0.055)")
    fig.add_vline(x=threshold, line_dash="dash", line_width=2,
                  line_color=_XR_CHART_THRESHOLD)
    fig.add_annotation(
        x=threshold, y=1.035, xref="x", yref="paper",
        xanchor="left" if threshold <= .65 else "right",
        text=f"<b>Threshold {threshold:g}</b>", showarrow=False,
        font=dict(color=_XR_CHART_THRESHOLD, size=11),
        bgcolor=_XR_CHART_BG, borderpad=4,
    )
    fig.update_layout(**xr_chart_layout(
        height,
        barmode="overlay",
        margin=dict(l=56, r=15, t=38, b=76),
        legend=dict(
            orientation="h", x=0.5, xanchor="center",
            y=-0.23, yanchor="top", font=dict(size=11, color=_XR_CHART_TEXT),
            itemclick=False, itemdoubleclick=False,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title=dict(text="Ransomware probability", font=dict(size=12)),
            range=[0, 1], tickmode="array", tickvals=[0, .2, .4, .6, .8, 1],
            tickformat=".1f", showgrid=True, gridcolor=_XR_CHART_GRID,
            gridwidth=1, zeroline=False, showline=True, linecolor="#37536D",
            ticks="outside", tickcolor="#37536D", tickfont=dict(color=_XR_CHART_MUTED),
            fixedrange=False,
        ),
        yaxis=dict(
            title=dict(text="Events", font=dict(size=12)),
            rangemode="tozero", showgrid=True, gridcolor=_XR_CHART_GRID,
            gridwidth=1, zeroline=False, showline=False,
            tickfont=dict(color=_XR_CHART_MUTED),
        ),
    ))
    return fig


def render_xr_overview_chart(fig, key, interactive=False):
    # Use the explicit Plotly styling; the legacy chart helper would override
    # the new chart surface and grid colours. Other charts still use it.
    st.plotly_chart(
        fig, key=key, use_container_width=True, theme=None,
        config={"displaylogo": False, "displayModeBar": "hover" if interactive else False,
                "scrollZoom": False},
    )


# Hide only Streamlit chrome. Keep the toolbar layout alive so the native
# expand-sidebar button can still be shown when the sidebar is collapsed.
st.markdown(
    """
    <style>
    /* Hiding a parent with display:none also removes its sidebar opener.
       Use visibility instead, then restore the native sidebar controls. */
    :is([data-testid="stToolbar"], .stAppToolbar),
    :is([data-testid="stToolbar"], .stAppToolbar) * {
        visibility: hidden !important;
    }

    /* Explicitly restore sidebar controls (current/legacy Streamlit IDs).
       Their native display/position and collapsed state remain untouched. */
    :is([data-testid="stToolbar"], .stAppToolbar) :is(
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"],
        button[aria-label*="sidebar" i],
        button[title*="sidebar" i]
    ),
    :is([data-testid="stToolbar"], .stAppToolbar) :is(
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"],
        button[aria-label*="sidebar" i],
        button[title*="sidebar" i]
    ) * {
        visibility: visible !important;
    }

    /* Separate right-side developer actions must stay hidden. */
    [data-testid="stHeader"] [data-testid="stDeployButton"],
    [data-testid="stHeader"] [data-testid="stMainMenu"],
    [data-testid="stHeader"] #MainMenu,
    [data-testid="stHeader"] [data-testid="stStatusWidget"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# All paths are relative to app.py, not the current terminal directory.
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
TRAIN_PATH = ROOT / "data" / "Dataset-imbalanced-10_train_70.csv"
BASE_PATH = MODELS / "rf_baseline.joblib"
FINAL_PATH = MODELS / "rf_final.joblib"
INFO_PATH = MODELS / "model_info.json"
TARGET = "target-class"
EXCLUDED = {TARGET, "target-class-name", "@timestamp"}
# Match the categorical/numeric grouping used in notebook LIME.
NUMERIC_COLS = {
    "source.port", "destination.port", "process.thread.id",
    "process.parent.pid", "winlog.event_data.TargetProcessId",
    "winlog.event_data.LogonId", "winlog.event_data.GrantedAccess",
}
SEED = 42

# ============================================================
# MODEL ARTIFACTS / DATA VALIDATION
# ============================================================
def model_features(model):
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model was not fitted with named DataFrame columns.")
    result = [str(c) for c in model.feature_names_in_]
    if len(result) != len(set(result)) or EXCLUDED.intersection(result):
        raise ValueError("Model has duplicate or excluded feature names.")
    return result


def malware_class_index(model):
    classes = np.asarray(model.classes_)
    if set(classes.tolist()) != {0, 1}:
        raise ValueError("The model must have binary classes 0 and 1.")
    return int(np.flatnonzero(classes == 1)[0])


@st.cache_resource(show_spinner=False)
def load_models(base_stamp, final_stamp, info_stamp):
    # Load trusted models exported from the project's own notebook only.
    base = joblib.load(BASE_PATH)
    final = joblib.load(FINAL_PATH)
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    base_cols = model_features(base)
    final_cols = model_features(final)
    if len(base_cols) != 47 or len(final_cols) != 10:
        raise ValueError("Expected a 47-feature baseline and 10-feature final model.")
    if final_cols != list(info["features"]):
        raise ValueError("model_info.json feature order does not match rf_final.joblib.")
    if not set(final_cols).issubset(base_cols):
        raise ValueError("Final features are not a subset of the baseline features.")
    threshold = float(info["threshold"])
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid model decision threshold.")
    malware_class_index(base)
    malware_class_index(final)
    # Limit parallelism because the notebook previously encountered MemoryError.
    base.set_params(n_jobs=2)
    final.set_params(n_jobs=2)
    return base, final, base_cols, final_cols, threshold


def prepare_numeric(df, columns):
    """Validate prepared values; never silently encode, scale, impute or drop rows."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError("Missing required feature(s): " + ", ".join(missing))
    if df.empty:
        raise ValueError("The uploaded CSV contains no events.")
    result = df.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(result.to_numpy(dtype=float))
    if bad.any():
        broken = result.columns[bad.any(axis=0)].tolist()
        raise ValueError(
            "Missing or non-numeric values in: " + ", ".join(broken)
            + ". Upload the dataset processed in Jupyter, not raw Sysmon data."
        )
    return result


def get_target(df):
    if TARGET not in df.columns:
        return None
    y = pd.to_numeric(df[TARGET], errors="coerce")
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("target-class must contain only 0 (Goodware) and 1 (Ransomware).")
    return y.astype(int).to_numpy()


def probability(model, X):
    return model.predict_proba(X)[:, malware_class_index(model)]


def predict_with_threshold(model, X, threshold):
    p = probability(model, X)
    # Same strict comparison as the notebook.
    return (p > threshold).astype(int), p


def binary_metrics(y, pred, p):
    metrics = {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
    }
    both = np.unique(y).size == 2
    metrics["AP"] = average_precision_score(y, p) if both else np.nan
    metrics["ROC-AUC"] = roc_auc_score(y, p) if both else np.nan
    return metrics


@st.cache_data(show_spinner=False)
def training_background(columns, train_stamp):
    train = pd.read_csv(TRAIN_PATH, usecols=list(columns))
    ref = train.sample(n=min(20000, len(train)), random_state=SEED)
    return prepare_numeric(ref, list(columns))


# ============================================================
# XAI: BASELINE MODEL / BOUNDED SAMPLES
# ============================================================
def sampled_positions(n, size, y=None, balanced=False):
    """Reproducible sample, optionally with both classes represented."""
    rng = np.random.default_rng(SEED)
    size = min(n, size)
    if y is None or np.unique(y).size != 2 or size < 2:
        return np.sort(rng.choice(n, size=size, replace=False))
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    want_pos = size // 2 if balanced else max(1, round(size * len(pos) / n))
    n_pos = min(len(pos), size - 1, want_pos)
    n_neg = min(len(neg), size - n_pos)
    n_pos = min(len(pos), size - n_neg)
    ids = np.r_[rng.choice(pos, size=n_pos, replace=False),
                rng.choice(neg, size=n_neg, replace=False)]
    return np.sort(ids)


def compute_shap(model, X, y):
    import shap
    ids = sampled_positions(len(X), 300, y, balanced=True)
    sample = X.iloc[ids]
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(sample, check_additivity=False)
    j = malware_class_index(model)
    if isinstance(raw, list):
        values = np.asarray(raw[j])
    else:
        values = np.asarray(raw)
        if values.ndim == 3 and values.shape[-1] == len(model.classes_):
            values = values[:, :, j]
        elif values.ndim == 3 and values.shape[0] == len(model.classes_):
            values = values[j, :, :]
    if values.shape != sample.shape:
        raise ValueError(f"Unexpected SHAP shape: {values.shape}")
    score = pd.Series(np.abs(values).mean(axis=0), index=X.columns, name="SHAP")
    return score, values, sample


def compute_lime(model, X, y, p, ref):
    from lime.lime_tabular import LimeTabularExplainer
    cols = list(X.columns)
    cat_idx = [i for i, c in enumerate(cols) if c not in NUMERIC_COLS]
    # LIME background comes from training, not the uploaded test file.
    explainer = LimeTabularExplainer(
        ref.to_numpy(dtype=float), feature_names=cols,
        class_names=["Goodware", "Ransomware"],
        categorical_features=cat_idx, mode="classification", random_state=SEED,
    )
    j = malware_class_index(model)

    def predict(a):
        return model.predict_proba(pd.DataFrame(a, columns=cols))

    ids = sampled_positions(len(X), 30, y, balanced=True)
    accum = np.zeros(len(cols))
    for i in ids:
        exp = explainer.explain_instance(
            X.iloc[i].to_numpy(dtype=float), predict, labels=(j,),
            num_features=len(cols), num_samples=1000,
        )
        for feature_idx, weight in exp.as_map()[j]:
            accum[feature_idx] += abs(weight)

    # Show one true positive / false negative / true negative example if available.
    # Otherwise explain the event with the highest baseline ransomware probability.
    candidates = {"Highest-risk event": int(np.argmax(p))}
    if y is not None:
        pred = (p > 0.5).astype(int)
        for name, condition in [
            ("Detected ransomware (TP)", (y == 1) & (pred == 1)),
            ("Missed ransomware (FN)", (y == 1) & (pred == 0)),
            ("Correct goodware (TN)", (y == 0) & (pred == 0)),
        ]:
            positions = np.flatnonzero(condition)
            if len(positions):
                candidates[name] = int(positions[0])

    details = {}
    for name, i in candidates.items():
        exp = explainer.explain_instance(
            X.iloc[i].to_numpy(dtype=float), predict, labels=(j,),
            num_features=min(10, len(cols)), num_samples=1000,
        )
        details[name] = {
            "row": int(i) + 1, "probability": float(p[i]),
            "table": pd.DataFrame(exp.as_list(label=j),
                                  columns=["Condition", "Contribution"]),
        }
    return pd.Series(accum / len(ids), index=cols, name="LIME"), details


def pdp_grid(series, categorical, max_points=16):
    # Use observed codes only for nominal categories (no fictitious decimals).
    if categorical:
        return np.sort(series.value_counts().head(max_points).index.to_numpy(dtype=float))
    vals = np.sort(series.unique().astype(float))
    idx = np.unique(np.linspace(0, len(vals) - 1, min(len(vals), max_points), dtype=int))
    return vals[idx]


def compute_pdp(model, X, y):
    # Empirical partial dependence: replace one feature with each observed grid
    # value, predict, then average across a reference sample of test events.
    ids = sampled_positions(len(X), 180, y)
    sample = X.iloc[ids].astype(float)
    scores, curves = {}, {}
    for col in X.columns:
        grid = pdp_grid(X[col], col not in NUMERIC_COLS)
        copies = [sample.assign(**{col: value}) for value in grid]
        batch = pd.concat(copies, ignore_index=True)
        avg = probability(model, batch).reshape(len(grid), len(sample)).mean(axis=1)
        scores[col] = float(np.ptp(avg))
        curves[col] = pd.DataFrame({"Feature Value": grid, "Average Probability": avg})
    return pd.Series(scores, name="PDP"), curves


def compute_pfi(model, X, y):
    if y is None or np.unique(y).size != 2:
        raise ValueError("PFI requires ground-truth labels containing both classes.")
    ids = sampled_positions(len(X), 1200, y)
    result = permutation_importance(
        model, X.iloc[ids], np.asarray(y)[ids],
        scoring="average_precision", n_repeats=3,
        random_state=SEED, n_jobs=1,
    )
    detail = pd.DataFrame({
        "Feature": X.columns, "Importance": result.importances_mean,
        "Std": result.importances_std,
    }).sort_values("Importance", ascending=False)
    ranking = pd.Series(np.maximum(result.importances_mean, 0),
                        index=X.columns, name="PFI")
    return ranking, detail


def run_xai(model, X, y, p):
    result = {"scores": {}, "errors": {}}
    progress = st.progress(0, text="Starting XAI analysis...")
    tasks = [
        ("SHAP", lambda: compute_shap(model, X, y), ("shap_values", "shap_sample")),
        ("LIME", lambda: compute_lime(
            model, X, y, p, training_background(tuple(X.columns), TRAIN_PATH.stat().st_mtime)
        ), ("lime_details",)),
        ("PDP", lambda: compute_pdp(model, X, y), ("pdp_curves",)),
        ("PFI", lambda: compute_pfi(model, X, y), ("pfi_detail",)),
    ]
    for i, (name, task, keys) in enumerate(tasks):
        progress.progress(i / len(tasks), text=f"Calculating {name} on baseline model...")
        try:
            score, *details = task()
            result["scores"][name] = score
            result.update(zip(keys, details))
        except Exception as exc:
            result["errors"][name] = str(exc)
    progress.progress(1.0, text="XAI analysis finished.")
    return result


# ============================================================
# VISUAL COMPONENTS
# ============================================================
def layout(fig, **kwargs):
    style = dict(PLOTLY_LAYOUT)
    style.update(kwargs)
    fig.update_layout(**style)
    return fig


def compact_bar_height(n_rows):
    # Give every displayed feature enough vertical room without huge charts.
    return max(270, min(440, 100 + 17 * n_rows))


def compact_layout(fig, height, **kwargs):
    # Preserve the shared midnight theme; shrink only chart presentation.
    font = dict(PLOTLY_LAYOUT.get("font", {}))
    font["size"] = 11
    return layout(fig, height=height, font=font,
                  margin=dict(t=16, b=48, l=12, r=18), **kwargs)


def horizontal_bar(series, axis_title, colour=ACCENT_CYAN, height=None):
    series = series.sort_values(ascending=False).head(20).sort_values()
    fig = go.Figure(go.Bar(x=series.values, y=series.index, orientation="h",
                           marker_color=colour))
    return compact_layout(fig, height=height or compact_bar_height(len(series)),
                  showlegend=False,
                  xaxis=dict(title=axis_title, gridcolor=BORDER_LIGHT,
                             tickfont=dict(size=11)),
                  yaxis=dict(automargin=True, tickfont=dict(size=10)))


def draw_cm(y, pred, title):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    # With the fixed [Goodware, Ransomware] class order, these are TN, FP, FN, TP.
    tn, fp, fn, tp = (int(value) for value in cm.ravel())

    # Use the standard blue count heatmap on a white figure, independent
    # of the dashboard's dark theme. Display counts only inside the cells.
    with plt.style.context("default"):
        fig, ax = plt.subplots(figsize=(4.9, 3.7), dpi=110, facecolor="white")
        disp = ConfusionMatrixDisplay(cm, display_labels=["Goodware", "Ransomware"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(title, fontsize=12, pad=9, color="black")
        ax.set_xlabel("Predicted class", fontsize=10, color="black")
        ax.set_ylabel("Actual class", fontsize=10, color="black")
        ax.tick_params(axis="both", labelsize=10, colors="black")
        for label in disp.text_.ravel():
            label.set_fontsize(12)
        ax.grid(False)
        fig.tight_layout(pad=1.0)
        st.pyplot(fig, use_container_width=True, dpi=110, facecolor="white")
        plt.close(fig)

    # A compact 2x2 explanation grid stays inside the existing matrix panel.
    # Counts are derived from the active model's predictions, never hard-coded.
    cards = [
        ("True Negative (TN)", tn, SAFE, "Goodware correctly identified"),
        ("False Positive (FP)", fp, WARN, "False ransomware alert"),
        ("False Negative (FN)", fn, DANGER, "Ransomware missed"),
        ("True Positive (TP)", tp, SAFE, "Ransomware correctly detected"),
    ]
    card_html = []
    for label, value, accent, description in cards:
        card_html.append(
            f'<div style="background:linear-gradient(150deg,#14213A,#101B30);'
            f'border:1px solid {BORDER_LIGHT};border-top:2px solid {accent};'
            'border-radius:12px;padding:13px;min-width:0;min-height:96px;'
            'box-sizing:border-box;display:flex;flex-direction:column;">'
            f'<div style="font-family:Inter,sans-serif;color:{TEXT_MUTED};'
            f'font-size:11px;font-weight:700;line-height:1.35;overflow-wrap:anywhere;">{label}</div>'
            f'<div style="font-family:Plus Jakarta Sans,Inter,sans-serif;color:{accent};'
            f'font-size:24px;font-weight:800;line-height:1.25;margin:6px 0 8px;'
            f'overflow-wrap:anywhere;">{value:,}</div>'
            f'<div style="color:{TEXT_MUTED};font-size:11px;line-height:1.4;'
            f'margin-top:auto;overflow-wrap:anywhere;">{description}</div></div>'
        )
    st.markdown(
        '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));'
        'grid-auto-rows:1fr;align-items:stretch;gap:10px;margin:8px 0 0;'
        'width:100%;min-width:0;box-sizing:border-box;">'
        + "".join(card_html) + '</div>'
        '<div aria-hidden="true" style="display:block;height:14px;min-height:14px;'
        'font-size:0;line-height:0;">&nbsp;</div>',
        unsafe_allow_html=True,
    )


# Compact solid-colour evaluation cards, matching the Overview branding.
_XR_ANALYTICS_ITEMS = (
    ("Accuracy", "ACCURACY", "accuracy", "Overall correctness",
     '<circle cx="12" cy="12" r="9"/><path d="m8 12 2.6 2.7 5.4-5.7"/>'),
    ("Precision", "PRECISION", "precision", "Reliability of ransomware alerts",
     '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1" fill="white"/>'),
    ("Recall", "RECALL", "recall", "Ransomware detection sensitivity",
     '<path d="M4 17a8 8 0 0 1 16 0M7 17h10M12 17l4-7"/><path d="M5 14l2 1M19 14l-2 1M12 9v2"/>'),
    ("F1", "F1 SCORE", "f1", "Precision–recall balance",
     '<path d="M12 4v15M5 20h14M4 8h16M6 8l-3 6h6L6 8ZM18 8l-3 6h6l-3-6Z"/>'),
    ("AP", "AVERAGE PRECISION (AP)", "ap", "Average precision",
     '<path d="M4 4v16h16M7 14l4-4 3 2 5-6M15 6h4v4"/>'),
    ("ROC-AUC", "ROC-AUC", "roc", "Discrimination across thresholds",
     '<path d="M4 4v16h16M5 19l14-14" stroke-dasharray="2 3"/><path d="M5 19V12c0-4 4-7 10-7h4"/>'),
)

_XR_ANALYTICS_CSS = """
<style>
.xr-analytics-wrap {
    container-name: xr-analytics;
    container-type: inline-size;
    width: 100%;
}
.xr-analytics-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 13px 16px;
    width: 100%;
    margin: 3px 0 6px;
}
.xr-analytics-card {
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
    justify-content: space-between;
    min-width: 0;
    min-height: 116px;
    padding: 13px 16px 12px;
    color: #FFFFFF;
    background: var(--xr-accent);
    border: 1px solid rgba(255, 255, 255, .19);
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, .14);
}
.xr-analytics-card.accuracy  { --xr-accent: #087B54; }
.xr-analytics-card.precision { --xr-accent: #1555D5; }
.xr-analytics-card.recall    { --xr-accent: #B45309; }
.xr-analytics-card.f1        { --xr-accent: #6D45CB; }
.xr-analytics-card.ap        { --xr-accent: #087E83; }
.xr-analytics-card.roc       { --xr-accent: #C92F53; }
.xr-analytics-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-height: 26px;
    gap: 9px;
}
.xr-analytics-label {
    color: #FFFFFF !important;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: .035em;
    line-height: 1.35;
    overflow-wrap: break-word;
    min-width: 0;
}
.xr-analytics-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 30px;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: rgba(0, 0, 0, .15);
}
.xr-analytics-icon img {
    display: block !important;
    width: 19px !important;
    height: 19px !important;
    object-fit: contain;
    margin: 0 !important;
}
.xr-analytics-value {
    font-size: 26px;
    font-weight: 780;
    letter-spacing: -.035em;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
    color: #FFFFFF !important;
    margin: 4px 0 9px;
}
.xr-analytics-track {
    width: 100%;
    height: 5px;
    border-radius: 20px;
    background: rgba(0, 0, 0, .27);
    overflow: hidden;
}
.xr-analytics-fill {
    height: 100%;
    border-radius: 20px;
    background: #FFFFFF;
}
.xr-analytics-note {
    color: #FFFFFF !important;
    font-size: 11.5px;
    line-height: 1.35;
    margin-top: 7px;
    min-height: 15px;
}
@media (max-width: 700px) {
    .xr-analytics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; }
}
@media (max-width: 480px) {
    .xr-analytics-grid { grid-template-columns: minmax(0, 1fr); }
}
@container xr-analytics (max-width: 660px) {
    .xr-analytics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@container xr-analytics (max-width: 420px) {
    .xr-analytics-grid { grid-template-columns: minmax(0, 1fr); }
}
</style>
"""


def metric_table(metrics):
    # Use the existing model evaluation results; no scores are hard-coded.
    cards = []
    for key, label, variant, note, icon_path in _XR_ANALYTICS_ITEMS:
        raw = metrics[key]
        available = bool(pd.notna(raw)) and np.isfinite(raw)
        value = f"{float(raw) * 100:.2f}%" if available else "N/A"
        fraction = max(0.0, min(1.0, float(raw))) if available else None
        if fraction is None:
            track = '<div class="xr-analytics-track" aria-label="Not available"></div>'
        else:
            percentage = fraction * 100
            track = (
                f'<div class="xr-analytics-track" role="progressbar" aria-label="{escape(label)}" '
                f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percentage:.6f}">'
                f'<div class="xr-analytics-fill" style="width:{percentage:.6f}%"></div></div>'
            )
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            'fill="none" stroke="white" stroke-width="1.75" stroke-linecap="round" '
            'stroke-linejoin="round">' + icon_path + '</svg>'
        )
        uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
        cards.append(
            f'<div class="xr-analytics-card {variant}" role="listitem">'
            f'<div class="xr-analytics-top"><div class="xr-analytics-label">{escape(label)}</div>'
            f'<div class="xr-analytics-icon"><img alt="" src="{uri}"></div></div>'
            f'<div class="xr-analytics-value">{escape(value)}</div>'
            + track + f'<div class="xr-analytics-note">{escape(note)}</div></div>'
        )
    st.markdown(
        _XR_ANALYTICS_CSS + '<div class="xr-analytics-wrap"><div class="xr-analytics-grid" role="list">'
        + "".join(cards) + '</div></div>', unsafe_allow_html=True,
    )


# ============================================================
# XAI DISPLAY: SCROLLABLE RANKING TABLE & DEFAULT SHAP PLOT
# ============================================================
def render_live_xai_rankings(result, base_cols):
    raw = pd.concat(result["scores"].values(), axis=1).reindex(base_cols)
    # Preserve the previous normalisation and average calculation exactly.
    norm = raw.div(raw.max(axis=0).replace(0, np.nan), axis=1)
    norm = norm.where(raw.notna(), np.nan).fillna(0)
    norm["Mean normalised evidence"] = norm.mean(axis=1)

    # Feature names are regular text cells rather than muted index cells.
    # Rank represents the displayed live XAI ordering, never archived EMTVR.
    ranking = (norm.sort_values("Mean normalised evidence", ascending=False)
               .round(4).rename_axis("Feature").reset_index())
    ranking.insert(0, "Rank", np.arange(1, len(ranking) + 1, dtype=int))

    config = {
        "Rank": st.column_config.NumberColumn(
            "Rank", width=65, format="%d", help="Position in the live mean XAI ranking."),
        "Feature": st.column_config.TextColumn(
            "Feature", width=340, help="Original baseline model feature name."),
        "Mean normalised evidence": st.column_config.ProgressColumn(
            "Mean normalised evidence",
            min_value=0.0, max_value=1.0, format="%.4f", width=255,
            help="Mean of the normalised scores from the completed XAI techniques."),
    }
    for method in raw.columns:
        config[method] = st.column_config.NumberColumn(
            str(method), width=110, format="%.4f",
            help=f"Live {method} score normalised within that technique.",
        )

    # Keep standard Streamlit sorting, horizontal/vertical scrolling and
    # numeric values. Longer feature names receive more room.
    st.dataframe(
        ranking, hide_index=True, use_container_width=True,
        height=min(455, max(145, 35 * (len(ranking) + 1) + 7)),
        column_config=config,
    )
    st.caption("0–1 within each completed technique; this is not the EMTVR ranking.")
    st.download_button("Export live XAI scores", raw.to_csv(),
                       "live_xai_scores.csv", "text/csv")


def render_default_shap_beeswarm(values, sample):
    import shap

    # Use SHAP's original red/blue colours, glyphs, axes and colour bar.
    # Isolate Matplotlib styling so other dashboard charts retain dark blue.
    with plt.style.context("default"), plt.rc_context({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
    }):
        fig = plt.figure(figsize=(8.2, 4.6), facecolor="white")
        try:
            shap.summary_plot(
                values, sample, max_display=15,
                plot_size=(8.2, 4.6), show=False,
            )
            plotted = plt.gcf()
            plotted.patch.set_facecolor("white")
            for ax in plotted.get_axes():
                ax.set_facecolor("white")
            st.pyplot(
                plotted, use_container_width=False, dpi=110,
                facecolor="white", transparent=False,
            )
        finally:
            # summary_plot normally reuses the initial figure. Close both
            # if the installed SHAP version creates a separate figure.
            plt.close(plt.gcf())
            plt.close(fig)


def show_xai(result, base_cols):
    st.caption("Live explanations of the uploaded dataset, using the 47-feature baseline. "
               "These are descriptive and do not replace the training-derived EMTVR ranking.")
    for method, error in result["errors"].items():
        st.warning(f"{method} unavailable: {error}")
    if not result["scores"]:
        st.error("No XAI method completed. Check the messages above.")
        return

    tabs = st.tabs(["Rankings", "SHAP", "LIME", "PDP", "PFI"])
    with tabs[0]:
        render_live_xai_rankings(result, base_cols)

    with tabs[1]:
        if "SHAP" in result["scores"]:
            render_light_chart(horizontal_bar(result["scores"]["SHAP"], "Mean |SHAP value|"),
                            use_container_width=True)
            st.markdown("#### SHAP beeswarm")
            render_default_shap_beeswarm(result["shap_values"], result["shap_sample"])
            st.caption("Colour represents encoded feature values, not a meaningful order for categories.")
        else:
            st.info("SHAP result unavailable.")

    with tabs[2]:
        if "LIME" in result["scores"]:
            render_light_chart(horizontal_bar(result["scores"]["LIME"], "Mean |LIME weight|", ACCENT_VIOLET),
                            use_container_width=True)
            cases = result["lime_details"]
            name = st.selectbox("Local explanation", list(cases))
            case = cases[name]
            st.write(f"Event {case['row']} — baseline ransomware probability: {case['probability']:.2%}")
            table = case["table"].sort_values("Contribution")
            fig = go.Figure(go.Bar(
                x=table["Contribution"], y=table["Condition"], orientation="h",
                marker_color=[DANGER if x > 0 else SAFE for x in table["Contribution"]],
            ))
            render_light_chart(compact_layout(fig, height=compact_bar_height(len(table)),
                            xaxis=dict(title="Contribution to ransomware probability", gridcolor=BORDER_LIGHT),
                            yaxis=dict(automargin=True, tickfont=dict(size=10))), use_container_width=True)
            st.caption("Contributions are local approximations using the training-data background.")
        else:
            st.info("LIME result unavailable.")

    with tabs[3]:
        if "PDP" in result["scores"]:
            ranked = result["scores"]["PDP"].sort_values(ascending=False)
            render_light_chart(horizontal_bar(ranked, "PDP effect range", WARN),
                            use_container_width=True)
        else:
            st.info("PDP result unavailable.")

    with tabs[4]:
        if "PFI" in result["scores"]:
            detail = result["pfi_detail"].head(20).sort_values("Importance")
            fig = go.Figure(go.Bar(
                x=detail["Importance"], y=detail["Feature"], orientation="h",
                marker_color=ACCENT_BLUE,
                error_x=dict(type="data", array=detail["Std"], visible=True),
            ))
            render_light_chart(compact_layout(fig, height=compact_bar_height(len(detail)),
                            xaxis=dict(title="Mean decrease in average precision", gridcolor=BORDER_LIGHT),
                            yaxis=dict(automargin=True, tickfont=dict(size=10))), use_container_width=True)
            st.caption("3 permutations per feature. Negative scores mean shuffling improved AP on this sample.")
        else:
            st.info("PFI unavailable. A labelled dataset with both classes is required.")


def load_emtvr_evidence(base_cols):
    """Read the original training artifacts; never select features on uploaded test data."""
    result_dir = ROOT / "results" / "csv"
    methods = ["SHAP", "LIME", "PDP", "PFI"]
    ranking_path = result_dir / "emtvr_ranking.csv"
    scores_path = result_dir / "xai_scores.csv"
    missing = [str(p.relative_to(ROOT)) for p in (ranking_path, scores_path)
               if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing training artifact(s): " + ", ".join(missing))

    archived = pd.read_csv(ranking_path, index_col=0)
    scores = pd.read_csv(scores_path, index_col=0)
    archived.index = archived.index.map(str)
    scores.index = scores.index.map(str)

    required = ["ranking", "skor_purata", "undi", "ketidakstabilan", "EMTVR"]
    missing_cols = [c for c in required if c not in archived.columns]
    if missing_cols:
        raise ValueError("Missing EMTVR column(s): " + ", ".join(missing_cols))
    if set(scores.columns) != set(methods) or len(scores.columns) != len(methods):
        raise ValueError("xai_scores.csv must contain SHAP, LIME, PDP and PFI.")
    for name, table in (("emtvr_ranking.csv", archived), ("xai_scores.csv", scores)):
        if not table.index.is_unique or set(table.index) != set(base_cols):
            raise ValueError(f"{name} does not contain exactly the baseline model's "
                             f"{len(base_cols)} unique features.")

    archived = archived.loc[:, required].apply(pd.to_numeric, errors="raise")
    scores = scores.loc[:, methods].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(archived.to_numpy(dtype=float)).all() or not np.isfinite(
            scores.to_numpy(dtype=float)).all():
        raise ValueError("The saved EMTVR or XAI evidence contains non-finite values.")
    if not archived["ranking"].isin(range(1, len(base_cols) + 1)).all() or not (
            archived["ranking"].is_unique):
        raise ValueError("The saved EMTVR ranks must uniquely cover every baseline feature.")
    if not archived["undi"].isin(range(5)).all():
        raise ValueError("The archived vote counts must be integers from 0 to 4.")
    score_cols = ["skor_purata", "ketidakstabilan", "EMTVR"]
    for name, values in (("EMTVR evidence", archived[score_cols]), ("XAI scores", scores)):
        array = values.to_numpy(dtype=float)
        if (array < -1e-8).any() or (array > 1 + 1e-8).any():
            raise ValueError(f"{name} contains values outside the expected 0–1 range.")

    archived["ranking"] = archived["ranking"].astype(int)
    archived["undi"] = archived["undi"].astype(int)
    archived = archived.sort_values("ranking")
    scores = scores.reindex(archived.index)

    # Reconstruct only the voting evidence from the saved, training-derived scores.
    # The stored EMTVR ranking remains authoritative; this does not train or rerank models.
    ranks = scores.rank(ascending=False, method="min").astype(int)
    votes_by_method = ranks.le(15)
    if not np.array_equal(votes_by_method.sum(axis=1).to_numpy(),
                          archived["undi"].to_numpy()):
        raise ValueError("Training-artifact mismatch: reconstructed votes do not match "
                         "the archived EMTVR votes. Use CSVs from the same notebook run.")
    if not np.allclose(scores.mean(axis=1).to_numpy(),
                       archived["skor_purata"].to_numpy(), rtol=1e-6, atol=1e-6):
        raise ValueError("Training-artifact mismatch: the archived mean XAI scores "
                         "do not match xai_scores.csv.")
    return archived, scores, ranks, votes_by_method


# ============================================================
# DISTINCT EMTVR FEATURE-SELECTION PRESENTATION
# ============================================================
# The palette encodes actual XAI vote agreement, not the EMTVR score.
# Identical colours are used in both the rank chart and vote distribution.
_XR_EMTVR_VOTE_COLORS = {
    0: "#8999B6",
    1: "#349BFF",
    2: "#A985FF",
    3: "#35BFFF",
    4: "#12D99A",
}
_XR_EMTVR_ICONS = {
    "baseline": '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M4 9h16M4 14h16M10 4v16"/>',
    "final": '<path d="M4 5h16l-6 7v6l-4 2v-8L4 5Z"/><path d="m15 19 2 2 4-4"/>',
    "reduction": '<path d="M4 6h16M6 11h12M9 16h6M12 19v2"/><path d="m9 18 3 3 3-3"/>',
    "methods": '<circle cx="12" cy="12" r="3"/><path d="m5 5 4.8 4.8m4.4 4.4L19 19M19 5l-4.8 4.8m-4.4 4.4L5 19"/><circle cx="4" cy="4" r="2"/><circle cx="20" cy="4" r="2"/><circle cx="4" cy="20" r="2"/><circle cx="20" cy="20" r="2"/>',
}
_XR_EMTVR_SUMMARY_CSS = """
<style>
.xr-emtvr-summary {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 205px), 1fr));
    gap: 15px;
    margin: 5px 0 15px;
    width: 100%;
}
.xr-emtvr-card {
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
    min-width: 0;
    min-height: 145px;
    padding: 16px 18px;
    color: #FFFFFF;
    background: var(--emtvr-card-color);
    border: 1px solid rgba(255,255,255,.19);
    border-radius: 13px;
    box-shadow: 0 5px 14px rgba(0,0,0,.16);
}
.xr-emtvr-card.baseline  { --emtvr-card-color: #1555D5; }
.xr-emtvr-card.final     { --emtvr-card-color: #087E83; }
.xr-emtvr-card.reduction { --emtvr-card-color: #087B54; }
.xr-emtvr-card.methods   { --emtvr-card-color: #6D45CB; }
.xr-emtvr-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    min-height: 34px;
}
.xr-emtvr-label {
    font-weight: 700;
    color: #FFFFFF !important;
    font-size: 11.5px;
    line-height: 1.4;
    letter-spacing: .035em;
    overflow-wrap: break-word;
    min-width: 0;
}
.xr-emtvr-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 9px;
    flex: 0 0 34px;
    height: 34px;
    width: 34px;
    background: rgba(0,0,0,.15);
}
.xr-emtvr-icon img {
    display: block !important;
    width: 22px !important;
    height: 22px !important;
    margin: 0 !important;
    object-fit: contain;
}
.xr-emtvr-value {
    color: #FFFFFF !important;
    font-size: clamp(28px, 2.2vw, 34px);
    font-weight: 780;
    letter-spacing: -.04em;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    margin: 9px 0;
    overflow-wrap: anywhere;
}
.xr-emtvr-detail {
    color: #FFFFFF !important;
    font-size: 11.5px;
    font-weight: 500;
    line-height: 1.4;
    margin-top: auto;
}
.xr-emtvr-reduction-track {
    height: 5px;
    width: 100%;
    border-radius: 6px;
    background: rgba(0,0,0,.28);
    overflow: hidden;
    margin: 2px 0 7px;
}
.xr-emtvr-reduction-fill {height: 100%; background: #FFFFFF; border-radius: 6px;}
.xr-emtvr-methods {
    display: flex;
    gap: 4px;
    flex-wrap: wrap;
    margin-top: auto;
}
.xr-emtvr-method-chip {
    padding: 4px 6px;
    border-radius: 5px;
    background: rgba(0,0,0,.18);
    color: #FFFFFF !important;
    font-size: 11px;
    font-weight: 700;
    line-height: 1.3;
}
@media(max-width:700px) {
    .xr-emtvr-summary {gap: 11px;}
    .xr-emtvr-card {padding: 14px;min-height: 136px;}
}
</style>
"""


def render_emtvr_summary(n_base, n_final, methods):
    removed = n_base - n_final
    reduction = removed / n_base
    summary = [
        ("baseline", "BASELINE FEATURES", str(n_base), "Original model inputs"),
        ("final", "EMTVR SELECTED FEATURES", str(n_final), f"Selected from {n_base} baseline features"),
        ("reduction", "FEATURE REDUCTION", f"{reduction:.2%}", f"{removed} of {n_base} features removed"),
        ("methods", "XAI VOTING METHODS", str(len(methods)), "SHAP · LIME · PDP · PFI"),
    ]
    items = []
    for variant, label, value, detail in summary:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            'fill="none" stroke="white" stroke-width="1.6" stroke-linecap="round" '
            'stroke-linejoin="round">' + _XR_EMTVR_ICONS[variant] + '</svg>'
        )
        uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
        if variant == "reduction":
            pct = reduction * 100
            extra = (
                f'<div class="xr-emtvr-reduction-track" role="progressbar" '
                f'aria-label="Features removed" aria-valuemin="0" aria-valuemax="100" '
                f'aria-valuenow="{pct:.6f}">'
                f'<div class="xr-emtvr-reduction-fill" style="width:{pct:.6f}%"></div></div>'
                f'<div class="xr-emtvr-detail">{escape(detail)}</div>'
            )
        elif variant == "methods":
            extra = '<div class="xr-emtvr-methods">' + "".join(
                f'<span class="xr-emtvr-method-chip">{escape(method)}</span>' for method in methods
            ) + '</div>'
        else:
            extra = f'<div class="xr-emtvr-detail">{escape(detail)}</div>'
        items.append(
            f'<article class="xr-emtvr-card {variant}" role="listitem">'
            f'<div class="xr-emtvr-top"><div class="xr-emtvr-label">{escape(label)}</div>'
            f'<div class="xr-emtvr-icon"><img src="{uri}" alt=""></div></div>'
            f'<div class="xr-emtvr-value">{escape(value)}</div>{extra}</article>'
        )
    st.markdown(
        _XR_EMTVR_SUMMARY_CSS + '<div class="xr-emtvr-summary" role="list">'
        + "".join(items) + '</div>', unsafe_allow_html=True,
    )


def xr_emtvr_rank_figure(top):
    # Preserve saved rank order and the exact scores. Rank labels are only
    # display labels; neither the original table nor the model is re-ranked.
    feature_labels = [f"#{int(rank):02d}  {feature}" for rank, feature
                      in zip(top["ranking"], top.index)]
    vote_count = top["undi"].astype(int).tolist()
    score = top["EMTVR"].to_numpy()
    fig = go.Figure(go.Bar(
        x=score, y=feature_labels, orientation="h",
        marker=dict(color=[_XR_EMTVR_VOTE_COLORS[v] for v in vote_count],
                    line=dict(color="rgba(255,255,255,.22)", width=0.65)),
        text=[f"{v:.3f} · {votes}/4 votes" for v, votes in zip(score, vote_count)],
        textposition="outside", textfont=dict(color=_XR_CHART_TEXT, size=11),
        cliponaxis=False,
        customdata=np.column_stack((top["ranking"], top["undi"],
                                    top["skor_purata"], top["ketidakstabilan"])),
        hovertemplate=(
            "<b>%{y}</b><br>Rank: %{customdata[0]:.0f}<br>"
            "EMTVR score: %{x:.3f}<br>Votes: %{customdata[1]:.0f}/4<br>"
            "Mean XAI score: %{customdata[2]:.3f}<br>"
            "Instability: %{customdata[3]:.3f}<extra></extra>"
        ),
    ))
    max_score = float(top["EMTVR"].max())
    fig.update_layout(**xr_chart_layout(
        max(355, 100 + 29 * len(top)),
        margin=dict(t=16, b=48, l=12, r=120),
        showlegend=False, bargap=.24,
        xaxis=dict(title="EMTVR score", showgrid=True, gridcolor=_XR_CHART_GRID,
                   range=[0, min(1.0, max(.1, max_score * 1.18))],
                   tickfont=dict(color=_XR_CHART_MUTED), zeroline=False,
                   showline=True, linecolor="#37536D"),
        yaxis=dict(automargin=True, autorange="reversed",
                   categoryorder="array", categoryarray=feature_labels,
                   tickfont=dict(color=_XR_CHART_TEXT, size=11),
                   showgrid=False),
    ))
    return fig


def xr_emtvr_vote_figure(vote_counts, hover_details):
    # Keep the real counts and the pre-existing technique-combination tooltips.
    fig = go.Figure(go.Bar(
        x=[f"{i}/4" for i in range(5)],
        y=vote_counts.tolist(),
        marker=dict(color=[_XR_EMTVR_VOTE_COLORS[i] for i in range(5)],
                    line=dict(color="rgba(255,255,255,.25)", width=.7)),
        text=vote_counts.tolist(), textposition="outside",
        textfont=dict(color=_XR_CHART_TEXT, size=12), cliponaxis=False,
        customdata=hover_details,
        hovertemplate=(
            "<b>%{x} votes — %{y} features</b><br><br>"
            "%{customdata[0]}<extra></extra>"
        ),
        hoverlabel=dict(align="left", bgcolor="#172943",
                        bordercolor="#426689", font=dict(color=_XR_CHART_TEXT, size=12)),
    ))
    fig.update_layout(**xr_chart_layout(
        305,
        showlegend=False, bargap=.28,
        margin=dict(t=20, b=54, l=58, r=22),
        xaxis=dict(title="Number of XAI votes", type="category",
                   categoryorder="array", categoryarray=[f"{i}/4" for i in range(5)],
                   tickfont=dict(color=_XR_CHART_MUTED), showgrid=False,
                   showline=True, linecolor="#37536D"),
        yaxis=dict(title="Number of features", gridcolor=_XR_CHART_GRID,
                   rangemode="tozero", range=[0, max(1, float(vote_counts.max()) * 1.22)],
                   zeroline=False, tickformat="d", nticks=6,
                   tickfont=dict(color=_XR_CHART_MUTED)),
    ))
    return fig


def show_emtvr(base_cols, final_cols, evidence, evidence_error):
    st.subheader("EMTVR Feature Selection Analysis")
    st.caption("Training-derived EMTVR ranking and voting results.")

    n_base = len(base_cols)
    n_final = len(final_cols)
    methods = ["SHAP", "LIME", "PDP", "PFI"]
    render_emtvr_summary(n_base, n_final, methods)

    # The deployed model order remains available even if archived analysis files are missing.
    deployed = pd.DataFrame({"Model order": range(1, n_final + 1), "Feature": final_cols})
    if evidence_error is not None:
        st.warning(f"Training-derived EMTVR evidence is unavailable: {evidence_error}")
        st.caption("Keep emtvr_ranking.csv and xai_scores.csv in results/csv/ beside the "
                   "other notebook outputs. The saved final model is unchanged.")
        panel_title("🏆", f"Deployed Top-{n_final} Features (Model Order)")
        st.dataframe(deployed, hide_index=True, use_container_width=True)
        return

    archived, scores, ranks, votes_by_method = evidence
    top = archived.head(n_final)
    archive_top = top.index.tolist()
    if archive_top != list(final_cols):
        st.warning("The archived Top features or their order do not match the saved final "
                   "model. The charts show the archived ranking, not a new deployment.")
        with st.expander("Inspect deployed model feature order"):
            st.dataframe(deployed, hide_index=True, use_container_width=True)

    ranking_view = archived.rename(columns={
        "ranking": "Rank",
        "skor_purata": "Mean XAI score",
        "undi": "Votes",
        "ketidakstabilan": "Instability",
        "EMTVR": "EMTVR score",
    }).copy()
    ranking_view.insert(1, "Feature", ranking_view.index)
    ranking_view["Deployed"] = np.where(ranking_view.index.isin(final_cols), "Yes", "No")
    ranking_view["EMTVR Top"] = np.where(ranking_view["Rank"] <= n_final, "Yes", "No")
    table_cols = ["Rank", "Feature", "Votes", "Mean XAI score", "Instability",
                  "EMTVR score", "EMTVR Top", "Deployed"]
    rank_view = ranking_view[table_cols].round(3).reset_index(drop=True)

    vote_view = pd.DataFrame(index=archived.index)
    vote_view["Rank"] = archived["ranking"]
    vote_view["Feature"] = archived.index
    for method in methods:
        vote_view[method] = [
            f"{'✓' if voted else '—'} #{int(rank)}"
            for rank, voted in zip(ranks[method], votes_by_method[method])
        ]
    vote_view["Votes"] = archived["undi"]
    vote_view["EMTVR Top"] = np.where(archived["ranking"] <= n_final, "Yes", "No")
    vote_view["Deployed"] = np.where(archived.index.isin(final_cols), "Yes", "No")

    top_tab, vote_tab, full_tab = st.tabs([
        f"Top {n_final} Features", "Voting Analysis", f"Full Ranking ({n_base})"
    ])

    with top_tab:
        panel_title("🏆", f"Top-{n_final} EMTVR Feature Ranking")
        st.caption("Bar length = archived EMTVR score; colour and vote label = XAI voting agreement (0–4 votes).")
        render_xr_overview_chart(
            xr_emtvr_rank_figure(top), key="xr_emtvr_top_ranking", interactive=True,
        )
        st.dataframe(rank_view.head(n_final), hide_index=True, use_container_width=True,
                     height=min(490, 38 * (n_final + 1) + 12))
        st.caption("EMTVR scores and normalized instability are archived training results. "
                   "Lower instability indicates greater consistency across training folds.")

    with vote_tab:
        panel_title("📊", "Votes Received Across All Features")
        vote_counts = archived["undi"].value_counts().reindex(range(5), fill_value=0)

        # Keep the original five bars and add the exact training-derived
        # technique combinations to their hover tooltips.
        from html import escape
        hover_details = []
        for n_votes in range(5):
            group = votes_by_method.loc[archived["undi"].eq(n_votes), methods]
            combinations = {}
            for feature, row in group.iterrows():
                combination = tuple(method for method in methods if bool(row[method]))
                combinations.setdefault(combination, []).append(str(feature))

            if group.empty:
                detail = "No features in this vote group."
            elif n_votes == 0:
                detail = "No XAI technique awarded a vote."
                detail += "<br>See the All Features view in the voting matrix for feature names."
            else:
                lines = []
                # Current 1–4 vote groups have 12 or fewer features. For larger
                # future groups, show every combination count and keep the
                # individual names accessible in the voting matrix.
                show_names = len(group) <= 12
                for combination, names in sorted(
                        combinations.items(), key=lambda item: (-len(item[1]), item[0])):
                    methods_label = escape(" + ".join(combination))
                    lines.append(f"<b>{methods_label}</b> — {len(names)} "
                                 f"{'feature' if len(names) == 1 else 'features'}")
                    if show_names:
                        lines.extend(f"• {escape(name)}" for name in names)
                if not show_names:
                    lines.append("See the voting matrix for individual feature names.")
                detail = "<br>".join(lines)
            hover_details.append([detail])

        render_xr_overview_chart(
            xr_emtvr_vote_figure(vote_counts, hover_details),
            key="xr_emtvr_voting_distribution", interactive=True,
        )
        st.caption("Hover over a bar to view the exact voting technique combinations and feature names.")
        st.caption(f"{int((archived['undi'] > 0).sum())} features received at least one "
                   f"vote; {int((archived['undi'] == 4).sum())} received all four votes.")

        panel_title("🗳️", "Feature Voting Matrix")
        st.caption("✓ = this technique awarded a vote; — = no vote. "
                   "The number following each symbol is the feature's rank for that technique.")
        view = st.radio("Features to display",
                        [f"Top {n_final}", "At least one vote", f"All {n_base}"],
                        horizontal=True, key="emtvr_vote_view")
        if view == f"Top {n_final}":
            shown = vote_view.head(n_final)
        elif view == "At least one vote":
            shown = vote_view.loc[vote_view["Votes"] > 0]
        else:
            shown = vote_view
        st.dataframe(shown.reset_index(drop=True), hide_index=True, use_container_width=True,
                     height=min(560, max(110, 38 * (len(shown) + 1) + 12)))

    with full_tab:
        panel_title("📋", f"Complete Training-Derived Ranking ({n_base} Features)")
        st.dataframe(rank_view, hide_index=True, use_container_width=True, height=520)
        st.caption("Mean XAI score, vote count, instability and EMTVR score come "
                   "from the training artifacts. 'Deployed' indicates membership "
                   "in the saved final model.")

    # Export the actual archived values, plus the method evidence reconstructed
    # from the matching saved training XAI scores, at their original precision.
    export = archived.rename(columns={
        "ranking": "Rank", "skor_purata": "Mean_XAI_score",
        "undi": "Votes", "ketidakstabilan": "Instability", "EMTVR": "EMTVR_score",
    }).copy()
    export.insert(0, "Feature", export.index)
    for method in methods:
        export[f"{method}_score"] = scores[method]
        export[f"{method}_rank"] = ranks[method]
        export[f"{method}_vote"] = votes_by_method[method].astype(int)
    export["EMTVR_top_features"] = archived["ranking"] <= n_final
    export["Deployed_feature"] = archived.index.isin(final_cols)
    st.download_button("Export EMTVR ranking and voting evidence",
                       export.to_csv(index=False), "emtvr_analysis.csv", "text/csv",
                       key="download_emtvr_evidence")


def show_comparison(y, state):
    st.subheader("Model Comparison")
    if y is not None:
        st.markdown("#### Performance on the uploaded dataset")
        comparison = pd.DataFrame({
            "Baseline RF (47 features)": binary_metrics(y, state["pred_base"], state["p_base"]),
            "EMTVR RF (10 features)": binary_metrics(y, state["pred_final"], state["p_final"]),
        }).T
        st.dataframe(comparison.round(4), use_container_width=True)
        metrics = ["Accuracy", "Precision", "Recall", "F1", "AP", "ROC-AUC"]
        fig = go.Figure()
        for name, colour in zip(comparison.index, [ACCENT_VIOLET, ACCENT_CYAN]):
            fig.add_trace(go.Bar(name=name, x=metrics, y=comparison.loc[name, metrics],
                                 marker_color=colour))
        render_light_chart(layout(fig, height=430, barmode="group",
                        yaxis=dict(range=[0, 1.05], gridcolor=BORDER_LIGHT)),
                        use_container_width=True)
        st.download_button("Export uploaded-dataset metrics", comparison.to_csv(),
                           "model_comparison.csv", "text/csv")
    else:
        st.info("Upload ground-truth target-class labels to compare detection performance.")

# ============================================================
# APPLICATION
# ============================================================
try:
    baseline, final, base_cols, final_cols, final_threshold = load_models(
        BASE_PATH.stat().st_mtime, FINAL_PATH.stat().st_mtime, INFO_PATH.stat().st_mtime,
    )
except Exception as exc:
    st.error(f"Unable to load notebook model artifacts: {exc}")
    st.info("Expected models/rf_baseline.joblib, models/rf_final.joblib and models/model_info.json.")
    st.stop()

render_header("RANDOM FOREST + hXAI")
with st.sidebar:
    render_sidebar_header()
    page = render_sidebar_navigation()
    st.markdown("---")
    st.caption(f"Baseline: {len(base_cols)} features")
    st.caption(f"EMTVR final: {len(final_cols)} features")
    st.caption("SHAP + LIME + PDP + PFI")

with st.container(border=True):
    panel_title("📁", "Upload Dataset")
    st.caption("Upload a processed CSV to analyse ransomware behaviour.")
    uploaded = st.file_uploader(
        "Select processed numeric CSV", type=["csv"], label_visibility="collapsed",
        help="Use Dataset-imbalanced-10_test_30.csv. Numeric input only; target-class "
             "is optional for prediction and required for supervised evaluation and PFI.",
    )
    if uploaded is not None:
        compact_upload_after_selection()
# All analysis results, including archived EMTVR evidence, stay hidden
# until a processed dataset is uploaded and successfully validated below.
# Removing a file also clears predictions and live XAI from the last upload.
if uploaded is None:
    st.session_state.pop("radar_result", None)
    if page == "🏆  EMTVR Analysis":
        st.subheader("EMTVR Feature Selection Analysis")
        st.info("Upload a valid processed dataset to view the deployed model's EMTVR ranking and voting evidence.")
    elif page == "🎯  Detection Analytics":
        st.subheader("Detection Analytics")
        st.info("Upload a processed dataset to view detection metrics and feature importance.")
    elif page == "🧠  XAI Analysis":
        st.subheader("Hybrid Explainable AI Analysis")
        st.button("Run Full XAI Analysis", type="primary", disabled=True)
        st.info("Upload a processed dataset to enable XAI analysis.")
    elif page == "📈  Model Comparison":
        st.subheader("Model Comparison")
        st.info("Upload a processed dataset to compare the baseline and EMTVR models.")
    st.stop()

# Automatically run detection once per uploaded dataset.
# XAI is intentionally deferred until the XAI Analysis button is clicked.
key = hashlib.sha256(uploaded.getvalue()).hexdigest()
state = st.session_state.get("radar_result")
if not state or state.get("key") != key:
    st.session_state.pop("radar_result", None)
    try:
        with st.spinner("Validating numeric dataset and predicting with both models..."):
            uploaded.seek(0)
            df = pd.read_csv(uploaded)
            X = prepare_numeric(df, base_cols)
            y = get_target(df)
            pred_base, p_base = predict_with_threshold(baseline, X, 0.5)
            pred_final, p_final = predict_with_threshold(final, X.loc[:, final_cols], final_threshold)
            state = dict(key=key, X=X, y=y, pred_base=pred_base, p_base=p_base,
                         pred_final=pred_final, p_final=p_final)
            del df
            st.session_state.radar_result = state
    except Exception as exc:
        st.error(f"Detection failed: {exc}")
        st.stop()

y = state["y"]
pred = state["pred_final"]
p = state["p_final"]
if page == "📊  Overview":
    st.subheader("Detection Overview")
    st.caption("Detection overview — deployed EMTVR Random Forest (10 features)")
    total, flagged = len(pred), int((pred == 1).sum())
    goodware = total - flagged
    render_solid_overview_cards([
        ("events", "EVENTS ANALYSED", f"{total:,}", "CSV events"),
        ("ransomware", "RANSOMWARE FLAGGED", f"{flagged:,}", f"{flagged/total:.2%} of events"),
        ("goodware", "PREDICTED GOODWARE", f"{goodware:,}", f"{goodware/total:.2%} of events"),
        ("features", "SELECTED FEATURES", str(len(final_cols)), f"Threshold: {final_threshold:g}"),
    ])
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            panel_title("🍩", "Predicted Event Breakdown")
            render_xr_overview_chart(xr_donut_figure(goodware, flagged), key="xr_overview_donut")
    with right:
        with st.container(border=True):
            panel_title("🎯", "Ransomware Probability")
            render_xr_overview_chart(
                xr_probability_figure(p, final_threshold),
                key="xr_overview_probability", interactive=True,
            )

elif page == "🎯  Detection Analytics":
    st.subheader("Detection Analytics")
    choice = st.radio("Model", ["EMTVR final (10 features)", "Baseline (47 features)"],
                      horizontal=True)
    use_baseline = choice.startswith("Baseline")
    model = baseline if use_baseline else final
    cols = base_cols if use_baseline else final_cols
    yp = state["pred_base"] if use_baseline else pred
    prob = state["p_base"] if use_baseline else p
    if y is None:
        st.warning("Ground-truth target-class is missing. Evaluation metrics are unavailable.")
        importance_panel = st.container()
    else:
        metric_table(binary_metrics(y, yp, prob))
        st.write("")
        matrix_panel, importance_panel = st.columns([1, 1.5], gap="medium")
        with matrix_panel:
            with st.container(border=True):
                panel_title("🧩", "Confusion Matrix")
                draw_cm(y, yp, choice)
    with importance_panel:
        with st.container(border=True):
            panel_title("🌲", "Random Forest Feature Importance (impurity-based)")
            # More plotting room for the selected model, without oversized charts.
            importance_height = max(340, min(490, 105 + 23 * min(len(cols), 20)))
            importance_fig = horizontal_bar(
                pd.Series(model.feature_importances_, index=cols),
                "Relative feature importance", height=importance_height,
            )
            importance_fig.update_xaxes(tickfont=dict(size=12), title_font=dict(size=12))
            importance_fig.update_yaxes(tickfont=dict(size=11))
            render_light_chart(importance_fig, use_container_width=True)

elif page == "🧠  XAI Analysis":
    st.subheader("Hybrid Explainable AI Analysis")
    st.caption("Generate SHAP, LIME, PDP and PFI for the 47-feature baseline model.")
    if st.button("Run Full XAI Analysis", type="primary"):
        state.pop("xai", None)
        state.pop("xai_error", None)
        try:
            # One click triggers all four techniques, sequentially to reduce RAM use.
            state["xai"] = run_xai(baseline, state["X"], state["y"], state["p_base"])
            st.session_state.radar_result = state
            if state["xai"]["errors"]:
                st.warning("Some XAI methods were unavailable. See the details below.")
            else:
                st.success("All four XAI methods completed.")
        except Exception as exc:
            state["xai_error"] = str(exc) or type(exc).__name__
            st.session_state.radar_result = state
            st.error(f"XAI analysis failed: {exc}")
    if "xai" in state:
        show_xai(state["xai"], base_cols)
    elif state.get("xai_error"):
        st.warning("Live XAI did not complete. Click Run Full XAI Analysis to retry.")
    else:
        st.info("Click Run Full XAI Analysis to generate the four XAI results.")

elif page == "🏆  EMTVR Analysis":
    # Saved training evidence remains independent of live XAI and test inputs.
    emtvr_evidence = None
    emtvr_error = None
    try:
        emtvr_evidence = load_emtvr_evidence(base_cols)
    except Exception as exc:
        emtvr_error = str(exc) or type(exc).__name__
    show_emtvr(base_cols, final_cols, emtvr_evidence, emtvr_error)

elif page == "📈  Model Comparison":
    show_comparison(y, state)

