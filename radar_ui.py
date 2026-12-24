"""radar_ui.py — RADAR hXAI presentation layer, midnight blue analytics theme."""
from string import Template

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Existing design-token names are retained for app.py compatibility.
BG_PAGE = "#0B1222"
CARD_WHITE = "#14213A"  # legacy name: dark chart/input surface
CARD_NAVY = "#101B30"  # slightly deeper secondary surface
BORDER_LIGHT = "#344664"
ACCENT_CYAN = "#38BDF8"
ACCENT_BLUE = "#349BFF"
ACCENT_VIOLET = "#A985FF"
ACCENT_TEAL = "#22D3C5"
DANGER = "#FF5577"
SAFE = "#00DB83"
WARN = "#FFB020"
TEXT_DARK = "#F0F4FC"  # legacy name: high-contrast foreground
TEXT_MUTED = "#B7C6DC"
SHADOW = "0 4px 18px rgba(0,0,0,.24)"

# Overview aliases retain the same palette as the other modules.
OVERVIEW_BLUE = ACCENT_CYAN
OVERVIEW_RED = DANGER
OVERVIEW_GREEN = SAFE
OVERVIEW_VIOLET = ACCENT_VIOLET
OVERVIEW_HISTOGRAM = ACCENT_BLUE
OVERVIEW_THRESHOLD = WARN

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=CARD_WHITE,
    plot_bgcolor=CARD_WHITE,
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=TEXT_DARK, size=12),
    margin=dict(t=30, b=25, l=20, r=20),
    colorway=[ACCENT_CYAN, ACCENT_VIOLET, SAFE, WARN, DANGER, ACCENT_TEAL, ACCENT_BLUE],
    hoverlabel=dict(bgcolor=CARD_WHITE, bordercolor=BORDER_LIGHT,
                    font=dict(family="Inter, Segoe UI, Arial, sans-serif",
                              color=TEXT_DARK, size=12)),
)

# Native Streamlit widget colours are configured in .streamlit/config.toml.
_CSS = Template("""
<style>
html,body {font-family:Inter,"Segoe UI",system-ui,sans-serif;}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"] {
    background:$BG_PAGE !important;color:$TEXT_DARK;
}
header[data-testid="stHeader"] {background:$BG_PAGE !important;box-shadow:none !important;}
footer {visibility:hidden;}
[data-testid="stMainBlockContainer"],section[data-testid="stMain"] .block-container {
    max-width:1440px;padding-top:2.6rem;padding-bottom:2.5rem;
}
h1,h2,h3,h4 {
    font-family:Inter,"Segoe UI",system-ui,sans-serif !important;
    color:$TEXT_DARK !important;letter-spacing:-.035em;font-weight:700 !important;
}
h2 {font-size:1.65rem !important;line-height:1.3 !important;}
h3 {font-size:1.18rem !important;line-height:1.4 !important;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p {
    color:$TEXT_MUTED !important;font-size:13px;
}
::-webkit-scrollbar {width:8px;height:8px;}
::-webkit-scrollbar-track {background:transparent;}
::-webkit-scrollbar-thumb {background:#405575;border-radius:8px;}
::-webkit-scrollbar-thumb:hover {background:#60789F;}

/* Sidebar: midnight navy navigation, muted blue-violet selected state. */
[data-testid="stSidebar"] {
    background:linear-gradient(165deg,#192B48 0%,#111D34 30%,#0D172B 100%) !important;
    border-right:1px solid $BORDER_LIGHT !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:$TEXT_DARK;}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapsedControl"] button {
    background:#192842 !important;color:$ACCENT_CYAN !important;
    border:1px solid $BORDER_LIGHT !important;border-radius:9px !important;
    box-shadow:none !important;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapsedControl"] button:hover {
    background:#253A59 !important;border-color:#49678F !important;
}
.sidebar-brand {
    display:flex;align-items:center;gap:12px;padding:8px 4px 19px;
    border-bottom:1px solid $BORDER_LIGHT;margin-bottom:18px;
}
.sidebar-brand-icon {
    width:42px;height:42px;flex-shrink:0;border-radius:13px;
    display:flex;align-items:center;justify-content:center;color:#FFFFFF;
    background:linear-gradient(145deg,#2563EB,#703CCD);font-size:22px;font-weight:800;
    box-shadow:0 3px 10px rgba(98,130,220,.22);
}
.sidebar-brand-title {
    color:$TEXT_DARK;font-weight:800;font-size:20px;letter-spacing:-.025em;line-height:1.2;
}
.sidebar-brand-sub {color:$TEXT_MUTED;font-size:12px;margin-top:4px;}
.nav-section-label {
    font-size:10px;letter-spacing:.085em;text-transform:uppercase;
    color:$TEXT_MUTED;font-weight:700;margin:0 0 8px 4px;
}
/* Main-page radio controls remain native and accessible. */
[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {gap:5px;}
[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label {
    background:transparent !important;border:1px solid transparent !important;
    border-radius:10px !important;padding:11px 10px !important;
    width:100%;box-sizing:border-box;cursor:pointer !important;
    transition:background .14s ease,border-color .14s ease;
}
[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background:#1D2B46 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background:linear-gradient(110deg,#29466A,#383760) !important;border-color:#495C93 !important;
    box-shadow:inset 3px 0 0 $ACCENT_CYAN;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] p,
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color:#D2DCFF !important;font-weight:700 !important;
}
[data-testid="stRadio"] label:focus-within {outline:2px solid #91BEF4;outline-offset:2px;}

/* Main header */
.ops-header {
    display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;
    gap:16px;padding:19px 23px;
    background:radial-gradient(ellipse at top right,rgba(85,122,204,.17),transparent 62%),
               linear-gradient(135deg,#192B48,#111B31 70%);
    border:1px solid $BORDER_LIGHT;
    border-radius:15px;margin-bottom:12px;box-shadow:$SHADOW;
}
.ops-header-left {display:flex;gap:11px;align-items:center;min-width:0;}
.ops-header-mark {
    display:flex;align-items:center;justify-content:center;width:38px;height:38px;
    flex-shrink:0;border-radius:12px;background:#253A59;color:$ACCENT_CYAN;font-size:20px;
}
.ops-title {font-size:23px;font-weight:750;letter-spacing:-.035em;line-height:1.25;color:$TEXT_DARK;}
.ops-subtitle {font-size:12.5px;color:$TEXT_MUTED;margin-top:5px;line-height:1.5;}
.ops-header-badges {display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.ops-badge {
    display:inline-flex;align-items:center;gap:6px;background:#1B2B47;
    color:#C6D6EF;border:1px solid $BORDER_LIGHT;border-radius:8px;
    padding:7px 10px;font-size:11px;font-weight:600;
}
.ops-badge-status {color:$SAFE;background:#17372F;border-color:#31574C;}
.ops-live-dot {width:8px;height:8px;flex-shrink:0;border-radius:50%;background:$SAFE;}

/* Cards and panels */
[data-testid="stVerticalBlockBorderWrapper"] {
    background:linear-gradient(145deg,#192A45,#111C31 78%) !important;
    border:1px solid $BORDER_LIGHT !important;
    border-radius:15px !important;box-shadow:$SHADOW !important;
}
/* Explicit outer Overview frame, with matching inset on every side.
   No native Streamlit border is needed for the individual KPI. */
.overview-kpi-shell {
    display:block;width:100%;min-width:0;box-sizing:border-box;
    padding:14px;margin:0;background:$BG_PAGE;
    border:1px solid $BORDER_LIGHT;border-radius:12px;
}
.overview-kpi-shell > .metric-card {
    box-sizing:border-box;width:100%;max-width:100%;margin:0;
}
@media(max-width:700px) {
    .overview-kpi-shell {padding:10px;}
}
.panel-title {
    display:flex;align-items:center;gap:8px;color:$TEXT_DARK;
    font-size:14px;font-weight:700;margin-bottom:11px;padding-bottom:10px;
    border-bottom:1px solid #2E405D;
}
.panel-title span {display:inline-flex;align-items:center;justify-content:center;}
.metric-card {
    --card-accent:$OVERVIEW_BLUE;
    --card-bg:#153654;
    --card-border:#2B6899;
    --card-chip:#173F5D;
    display:flex;flex-direction:column;width:100%;min-width:0;
    min-height:158px;padding:17px 16px 16px;box-sizing:border-box;
    background:linear-gradient(145deg,var(--card-bg),#111C31 88%);
    border:1px solid var(--card-border);
    border-top:3px solid var(--card-accent);border-radius:14px;
    box-shadow:0 4px 12px rgba(0,0,0,.24);
    transition:box-shadow .18s ease,border-color .18s ease;
}
.metric-card:hover {
    border-color:var(--card-accent);
    box-shadow:0 7px 18px rgba(76,125,200,.14);
}
.metric-card.metric-danger {
    --card-accent:$OVERVIEW_RED;--card-bg:#362036;--card-border:#A04563;
    --card-chip:#321A2C;
}
.metric-card.metric-safe {
    --card-accent:$OVERVIEW_GREEN;--card-bg:#123B36;--card-border:#287F60;
    --card-chip:#164739;
}
.metric-card.metric-selection {
    --card-accent:$OVERVIEW_VIOLET;--card-bg:#2D254C;--card-border:#6652A8;
    --card-chip:#282142;
}
.metric-card-label {
    display:flex;align-items:center;gap:9px;color:$TEXT_MUTED;text-transform:uppercase;
    letter-spacing:.045em;font-size:11px;font-weight:650;line-height:1.35;
}
.metric-card-icon {
    display:inline-flex;align-items:center;justify-content:center;flex-shrink:0;
    width:32px;height:32px;border-radius:10px;font-size:15px;
    background:var(--card-chip);color:var(--card-accent);
}
.metric-card-value {
    margin-top:10px;color:var(--card-accent);font-size:31px;font-variant-numeric:tabular-nums;
    font-weight:750;line-height:1.15;letter-spacing:-.035em;overflow-wrap:anywhere;
}
.metric-card-sub {
    display:inline-block;align-self:flex-start;max-width:100%;box-sizing:border-box;
    margin-top:9px;padding:4px 8px;border-radius:7px;
    background:var(--card-chip);color:var(--card-accent);
    font-size:11px;font-weight:600;
}
.analytics-metric {
    background:linear-gradient(145deg,#1B2C49,#121E34 85%);
    border:1px solid $BORDER_LIGHT;border-top:3px solid var(--metric-accent);
    border-radius:13px;padding:11px 15px;min-height:108px;margin-bottom:5px;
    box-sizing:border-box;box-shadow:$SHADOW;display:flex;flex-direction:column;
}
.analytics-label {
    display:flex;align-items:center;gap:7px;text-transform:uppercase;
    letter-spacing:.055em;font-size:11px;font-weight:700;color:$TEXT_MUTED;
}
.analytics-dot {width:8px;height:8px;border-radius:50%;flex-shrink:0;background:var(--metric-accent);}
.analytics-value {
    font-size:25px;font-weight:750;color:var(--metric-accent);font-variant-numeric:tabular-nums;
    letter-spacing:-.035em;line-height:1.2;margin:5px 0 7px;
}
.analytics-track {height:5px;background:#2E405D;border-radius:5px;overflow:hidden;}
.analytics-fill {height:100%;background:var(--metric-accent);border-radius:5px;opacity:1;}
.analytics-note {color:$TEXT_MUTED;font-size:11.5px;line-height:1.35;margin-top:6px;}

/* Native Streamlit controls */
.stButton > button[kind="primary"],[data-testid="stBaseButton-primary"] {
    border:1px solid #3679F1 !important;background:#245DD0 !important;
    color:#FFFFFF !important;border-radius:9px !important;font-weight:650 !important;
    box-shadow:0 3px 9px rgba(36,93,208,.25) !important;
}
.stButton > button[kind="primary"] p,[data-testid="stBaseButton-primary"] p {color:#FFFFFF !important;}
.stButton > button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover {
    background:#2D6BE0 !important;border-color:#5A9BFF !important;
}
.stButton button:disabled,.stDownloadButton button:disabled {opacity:.55 !important;cursor:not-allowed !important;}
.stButton > button[kind="secondary"],[data-testid="stBaseButton-secondary"],.stDownloadButton > button {
    background:$CARD_WHITE !important;color:#C3D8FA !important;
    border:1px solid #425775 !important;border-radius:9px !important;
}
.stButton > button[kind="secondary"] p,[data-testid="stBaseButton-secondary"] p,.stDownloadButton > button p {
    color:#C3D8FA !important;
}
.stButton > button[kind="secondary"]:hover,[data-testid="stBaseButton-secondary"]:hover,.stDownloadButton > button:hover {
    background:#253A59 !important;border-color:#58729A !important;
}
/* Large, native CSV drop zone. The cloud glyph is decorative; the real
   Streamlit file input and its browse button remain fully functional. */
[data-testid="stFileUploader"] {
    background:transparent;border:0;padding:0;
}
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]) {
    display:flex !important;flex-direction:column !important;align-items:center !important;
    justify-content:center !important;gap:9px !important;text-align:center;
    box-sizing:border-box;width:100%;min-height:246px;padding:23px 18px !important;
    background:#101B30 !important;border:1.5px dashed #56749D !important;
    border-radius:15px !important;transition:border-color .16s ease,background .16s ease;
}
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]):hover,
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]):focus-within {
    background:#172844 !important;border-color:$ACCENT_CYAN !important;
}
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"])::before {
    content:"";display:block;flex-shrink:0;order:-3;
    width:66px;height:66px;border-radius:19px;
    background-color:#263E65;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48' fill='none'%3E%3Cpath d='M15 35h-3a8.5 8.5 0 0 1-.8-17A13 13 0 0 1 36 15.5a9.8 9.8 0 0 1-1 19.5h-3' stroke='%2338BDF8' stroke-width='2.8' stroke-linecap='round' stroke-linejoin='round'/%3E%3Cpath d='M24 37V21m-7 7 7-7 7 7' stroke='%2338BDF8' stroke-width='2.8' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E");
    background-size:40px;background-position:center;background-repeat:no-repeat;
}
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"])::after {
    content:"Drag and drop your CSV here";order:-2;font-size:16px;font-weight:700;
    color:$TEXT_DARK;line-height:1.4;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
    justify-content:center !important;align-items:center !important;text-align:center !important;
    color:$TEXT_MUTED !important;font-size:12px !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] svg {display:none;}
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]) button {
    flex-shrink:0;min-height:38px;padding:8px 18px !important;border-radius:9px !important;
    background:#245DD0 !important;border:1px solid #3679F1 !important;
    color:#FFFFFF !important;font-weight:650 !important;
    box-shadow:0 3px 7px rgba(36,93,208,.22);
}
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]) button:hover {
    background:#2D6BE0 !important;border-color:#5A9BFF !important;
}
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]) button p,
[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]) button svg {
    color:#FFFFFF !important;
}
/* Dataset requirements, shown only before a file has been selected. */
.upload-requirements {margin:16px 0 1px;}
.upload-requirements-title {color:$TEXT_DARK;font-size:14px;font-weight:700;margin:0 0 10px;}
.upload-requirements-grid {
    display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:10px;
}
.upload-requirement {
    background:#101B30;border:1px solid $BORDER_LIGHT;border-radius:10px;
    padding:12px 13px;min-width:0;display:flex;gap:10px;align-items:flex-start;
}
.upload-requirement-badge {
    display:flex;align-items:center;justify-content:center;flex-shrink:0;
    width:35px;height:35px;border-radius:9px;background:#233751;color:$ACCENT_CYAN;
    font-size:11px;font-weight:750;letter-spacing:.02em;
}
.upload-requirement-name {color:$TEXT_DARK;font-size:12px;font-weight:700;line-height:1.4;}
.upload-requirement-note {color:$TEXT_MUTED;font-size:11.5px;line-height:1.45;margin-top:3px;}
/* The app injects a small override after a file is selected, so analytics
   pages keep a compact upload control instead of a tall empty drop zone. */
div[data-baseweb="select"] > div {
    background:$CARD_WHITE !important;border:1px solid $BORDER_LIGHT !important;
    border-radius:9px !important;
}
div[data-baseweb="select"] > div:hover {border-color:#57729A !important;}
div[data-baseweb="tab-list"] {gap:3px;border-bottom:1px solid $BORDER_LIGHT;flex-wrap:nowrap;}
button[data-baseweb="tab"] {
    border-radius:8px 8px 0 0 !important;color:$TEXT_MUTED !important;
    font-weight:600 !important;padding:10px 13px !important;background:transparent !important;
}
button[data-baseweb="tab"]:hover {color:$ACCENT_CYAN !important;background:#1D3150 !important;}
button[data-baseweb="tab"][aria-selected="true"] {color:$ACCENT_CYAN !important;}
div[data-baseweb="tab-highlight"] {background:$ACCENT_CYAN !important;height:3px !important;}
div[data-baseweb="tab-border"] {background:transparent !important;}
[data-testid="stDataFrame"] {border-radius:10px;overflow:hidden;border:1px solid $BORDER_LIGHT;}
[data-testid="stPlotlyChart"] {background:$CARD_WHITE;border-radius:12px;}
[data-testid="stAlert"] {border-radius:10px;}
hr {border-color:$BORDER_LIGHT !important;}
.research-note {
    padding:13px 16px;border-left:3px solid $ACCENT_CYAN;border-radius:8px;
    background:#162B43;color:$TEXT_MUTED;font-size:13px;line-height:1.55;
}
.empty-state {text-align:center;padding:46px 20px;}
.empty-state .big {
    display:flex;align-items:center;justify-content:center;width:64px;height:64px;
    margin:0 auto 15px;border-radius:20px;background:#243653;font-size:28px;
}
.empty-state .t {font-size:20px;font-weight:700;letter-spacing:-.025em;color:$TEXT_DARK;}
.empty-state .s {font-size:13px;color:$TEXT_MUTED;margin-top:7px;}
@media(max-width:700px){
    [data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem;}
    .ops-header{padding:16px;}
    .ops-title{font-size:19px;}
    .metric-card-value{font-size:28px;}
}
/* Explicit dark-theme contrast. Native text must stay readable even
   when a browser has a saved light-theme preference. */
[data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
[data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p,
[data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] span,
[data-testid="stAppViewContainer"] [data-testid="stRadio"] label,
[data-testid="stAppViewContainer"] [data-testid="stRadio"] label p,
[data-testid="stAppViewContainer"] [data-testid="stRadio"] label span,
[data-testid="stAppViewContainer"] [data-testid="stRadio"] [data-testid="stMarkdownContainer"],
[data-testid="stAppViewContainer"] [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p {
    color:$TEXT_DARK !important;
    opacity:1 !important;
}
[data-testid="stAppViewContainer"] [data-testid="stRadio"] label:has(input:checked) p,
[data-testid="stAppViewContainer"] [data-testid="stRadio"] label[data-checked="true"] p {
    color:#D2DCFF !important;font-weight:650;
}
[data-testid="stRadio"] input[type="radio"] {accent-color:$ACCENT_CYAN;}
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] *,
[data-testid="stAppViewContainer"] [data-testid="stCaption"],
[data-testid="stAppViewContainer"] [data-testid="stCaption"] * {
    color:$TEXT_MUTED !important;opacity:1 !important;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
    color:$TEXT_DARK;
}
[data-testid="stAppViewContainer"] button[data-baseweb="tab"],
[data-testid="stAppViewContainer"] button[data-baseweb="tab"] p,
[data-testid="stAppViewContainer"] button[data-baseweb="tab"] span {
    color:$TEXT_MUTED !important;
}
[data-testid="stAppViewContainer"] button[data-baseweb="tab"][aria-selected="true"],
[data-testid="stAppViewContainer"] button[data-baseweb="tab"][aria-selected="true"] p,
[data-testid="stAppViewContainer"] button[data-baseweb="tab"][aria-selected="true"] span {
    color:$ACCENT_CYAN !important;
}
[data-testid="stAppViewContainer"] div[data-baseweb="select"] > div,
[data-testid="stAppViewContainer"] div[data-baseweb="select"] input,
[data-testid="stAppViewContainer"] div[data-baseweb="select"] span,
[data-testid="stAppViewContainer"] div[data-baseweb="input"] input,
[data-testid="stAppViewContainer"] textarea {
    background-color:$CARD_WHITE !important;color:$TEXT_DARK !important;
    caret-color:$TEXT_DARK;
}
div[data-baseweb="popover"] [role="listbox"],ul[role="listbox"] {
    background:$CARD_WHITE !important;color:$TEXT_DARK !important;
}
div[data-baseweb="popover"] [role="option"],ul[role="listbox"] [role="option"],
div[data-baseweb="popover"] [role="option"] span {
    color:$TEXT_DARK !important;
}
div[data-baseweb="popover"] [role="option"]:hover,ul[role="listbox"] [role="option"]:hover {
    background:#243653 !important;color:$TEXT_DARK !important;
}
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] p,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"],
[data-testid="stFileUploaderFileData"] small,
[data-testid="stFileUploaderFileData"] span {
    color:$TEXT_DARK !important;opacity:1 !important;
}
/* Explicit button contrast: preserve white text only on solid blue buttons. */
[data-testid="stAppViewContainer"] :is([data-testid="stBaseButton-primary"],.stButton button[kind="primary"]) *,
[data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] > button *,
[data-testid="stAppViewContainer"] [data-testid="stFileUploader"] section button * {
    color:#FFFFFF !important;
}
[data-testid="stAppViewContainer"] :is([data-testid="stBaseButton-secondary"],.stButton button[kind="secondary"],.stDownloadButton button) * {
    color:#C3D8FA !important;
}
[data-testid="stAppViewContainer"] {
    color-scheme:dark;
}
[data-testid="stAppViewContainer"] [data-testid="stRadio"] label:has(input:checked) p,
[data-testid="stAppViewContainer"] [data-testid="stRadio"] label[data-checked="true"] p {
    color:#E0E8FF !important;
}
[data-testid="stAppViewContainer"] [data-testid="stFileUploaderFileName"],
[data-testid="stAppViewContainer"] [data-testid="stFileUploaderFileData"] {
    color:$TEXT_DARK !important;
}
[data-testid="stAppViewContainer"] div[data-baseweb="input"] > div,
[data-testid="stAppViewContainer"] div[data-baseweb="textarea"] > div {
    background:$CARD_WHITE !important;border-color:$BORDER_LIGHT !important;
}
[data-testid="stAppViewContainer"] [data-testid="stTooltipIcon"] svg,
[data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button:not([kind="primary"]) svg {
    color:$TEXT_MUTED;
}
[data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] a {
    color:$ACCENT_CYAN;
}
[data-testid="stDataFrame"] {
    background:$CARD_WHITE;
}
</style>
""")


def inject_css():
    css = _CSS.substitute(
        BG_PAGE=BG_PAGE, CARD_WHITE=CARD_WHITE, CARD_NAVY=CARD_NAVY,
        BORDER_LIGHT=BORDER_LIGHT, ACCENT_CYAN=ACCENT_CYAN,
        ACCENT_BLUE=ACCENT_BLUE, DANGER=DANGER, SAFE=SAFE, WARN=WARN,
        TEXT_DARK=TEXT_DARK, TEXT_MUTED=TEXT_MUTED, SHADOW=SHADOW,
        OVERVIEW_BLUE=OVERVIEW_BLUE, OVERVIEW_RED=OVERVIEW_RED,
        OVERVIEW_GREEN=OVERVIEW_GREEN, OVERVIEW_VIOLET=OVERVIEW_VIOLET,
    )
    st.markdown(css, unsafe_allow_html=True)


def style_fig(fig):
    """Style Matplotlib plots for a midnight dashboard without changing their data."""
    fig.patch.set_facecolor(CARD_WHITE)
    fig.patch.set_alpha(1)
    for ax in fig.get_axes():
        ax.set_facecolor(CARD_WHITE)
        ax.tick_params(colors=TEXT_MUTED)
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)
        ax.title.set_color(TEXT_DARK)
        for spine in ax.spines.values():
            spine.set_color(BORDER_LIGHT)
    return fig


def panel_title(icon, text):
    st.markdown(f'<div class="panel-title"><span>{icon}</span>{text}</div>',
                unsafe_allow_html=True)


def metric_card(icon, label, value, sub=None, variant="metric-default"):
    if variant == "metric-default" and label.strip().upper() == "SELECTED FEATURES":
        variant = "metric-selection"
    sub_html = f'<div class="metric-card-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="overview-kpi-shell"><div class="metric-card {variant}">'
        f'<div class="metric-card-label"><span class="metric-card-icon">{icon}</span>{label}</div>'
        f'<div class="metric-card-value">{value}</div>{sub_html}</div></div>',
        unsafe_allow_html=True,
    )


def analytics_metric_card(label, value, accent, note=""):
    value_text = f"{value*100:.2f}%" if pd.notna(value) else "N/A"
    pct = 0 if pd.isna(value) else max(0, min(100, value * 100))
    st.markdown(
        f'<div class="analytics-metric" style="--metric-accent:{accent};">'
        f'<div class="analytics-label"><span class="analytics-dot"></span>{label}</div>'
        f'<div class="analytics-value">{value_text}</div>'
        f'<div class="analytics-track"><div class="analytics-fill" style="width:{pct:.1f}%"></div></div>'
        f'<div class="analytics-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def render_header(model_name="RANDOM FOREST"):
    st.markdown(
        f'<div class="ops-header"><div class="ops-header-left">'
        f'<div class="ops-header-mark">🛰️</div><div>'
        f'<div class="ops-title">Threat Intelligence Detection</div>'
        f'<div class="ops-subtitle">Behavioural Ransomware Detection · Hybrid Explainable AI</div>'
        f'</div></div><div class="ops-header-badges">'
        f'<span class="ops-badge">{model_name}</span>'
        f'<span class="ops-badge ops-badge-status"><span class="ops-live-dot"></span>Models ready</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_sidebar_header():
    st.markdown(
        '<div class="sidebar-brand"><div class="sidebar-brand-icon">R</div>'
        '<div><div class="sidebar-brand-title">RADAR</div>'
        '<div class="sidebar-brand-sub">hXAI Security Analytics</div></div></div>'
        '<div class="nav-section-label">Research Modules</div>',
        unsafe_allow_html=True,
    )


def compact_upload_after_selection():
    # Keep the native upload control available for replacing/removing the file.
    # This stylesheet is emitted only after the user selects a file.
    st.markdown(
        '<style>'
        '[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"]){'
        'min-height:74px!important;flex-direction:row!important;flex-wrap:wrap!important;'
        'justify-content:flex-start!important;gap:10px!important;padding:10px 13px!important;}'
        '[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"])::before{'
        'width:34px!important;height:34px!important;border-radius:9px!important;'
        'background-size:23px!important;}'
        '[data-testid="stFileUploader"] :is(section,[data-testid="stFileUploaderDropzone"])::after{'
        'display:none!important;}'
        '</style>',
        unsafe_allow_html=True,
    )


def render_empty_state():
    """Show the actual dataset requirements rather than a second empty panel."""
    st.markdown(
        '<div class="upload-requirements">'
        '<div class="upload-requirements-title">Dataset requirements</div>'
        '<div class="upload-requirements-grid">'
        '<div class="upload-requirement"><div class="upload-requirement-badge">CSV</div>'
        '<div><div class="upload-requirement-name">Processed RADAR data</div>'
        '<div class="upload-requirement-note">Upload a CSV file, not raw Sysmon logs.</div></div></div>'
        '<div class="upload-requirement"><div class="upload-requirement-badge">47</div>'
        '<div><div class="upload-requirement-name">Numeric features</div>'
        '<div class="upload-requirement-note">Include all baseline model feature columns.</div></div></div>'
        '<div class="upload-requirement"><div class="upload-requirement-badge">0/1</div>'
        '<div><div class="upload-requirement-name">Optional target-class label</div>'
        '<div class="upload-requirement-note">Needed for performance metrics and PFI; optional for detection.</div></div></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_light_chart(fig, **kwargs):
    """Keep Plotly text readable regardless of Streamlit's saved theme."""
    # Preserve Plotly's explicit dark template instead of inheriting the
    # browser's Streamlit chart theme. The function keeps its legacy name.
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_WHITE,
        plot_bgcolor=CARD_WHITE,
        font=dict(color=TEXT_DARK),
        legend=dict(font=dict(color=TEXT_DARK)),
        hoverlabel=dict(bgcolor=CARD_WHITE, bordercolor=BORDER_LIGHT,
                        font=dict(color=TEXT_DARK)),
    )
    # Explicit axis colors also cover layout-specific xaxis/yaxis dictionaries.
    axis_style = dict(
        color=TEXT_DARK, tickfont=dict(color=TEXT_DARK),
        title_font=dict(color=TEXT_DARK), gridcolor=BORDER_LIGHT,
        linecolor=BORDER_LIGHT, zerolinecolor=BORDER_LIGHT,
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    kwargs["theme"] = None
    return st.plotly_chart(fig, **kwargs)


def donut_figure(total_benign, total_malicious, height=320):
    total = total_benign + total_malicious
    pct = (total_malicious / total * 100) if total else 0
    fig = go.Figure(
        go.Pie(
            labels=["Goodware", "Ransomware"],
            values=[total_benign, total_malicious],
            hole=0.72,
            marker=dict(colors=[OVERVIEW_GREEN, OVERVIEW_RED], line=dict(color=CARD_WHITE, width=3)),
            textinfo="none",
            hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
            sort=False,
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT, height=height,
        legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center", font=dict(color=TEXT_MUTED)),
        annotations=[
            dict(text=f"<b>{pct:.1f}%</b>", x=0.5, y=0.54, showarrow=False,
                 font=dict(size=30, color=OVERVIEW_RED, family="Inter, Segoe UI, sans-serif")),
            dict(text="RANSOMWARE", x=0.5, y=0.42, showarrow=False,
                 font=dict(size=11, color=TEXT_MUTED)),
        ],
    )
    return fig


def confidence_figure(y_pred_proba, height=320):
    fig = go.Figure(
        go.Histogram(
            x=y_pred_proba, nbinsx=30,
            marker=dict(color=OVERVIEW_HISTOGRAM, line=dict(color=CARD_WHITE, width=1)),
            opacity=1.0,
            hovertemplate="Probability %{x}<br>Events: %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color=OVERVIEW_THRESHOLD,
                  annotation_text="Decision threshold", annotation_font_color=OVERVIEW_THRESHOLD)
    fig.update_layout(
        **PLOTLY_LAYOUT, height=height, bargap=0.05,
        xaxis=dict(title="Ransomware Probability", gridcolor=BORDER_LIGHT,
                   color=TEXT_MUTED, range=[0, 1]),
        yaxis=dict(title="Events", gridcolor=BORDER_LIGHT, color=TEXT_MUTED),
    )
    return fig
