"""
Pakistan Air Quality and Weather — Phase 01 (ETL + EDA), Phase 02 (scikit-learn forecast) and Phase 03 (PyTorch + MLflow) dashboard, built with Streamlit.

Run locally:   streamlit run streamlit_app.py
Appearance:    kinetic typography (animated variable-font headlines, ticker, hover motion). Sidebar > Appearance: accent colour (Ocean, Forest, Sunset, Violet, Rose, Slate) and Auto / Light / Dark mode.
"""
import contextlib
from html import escape as _esc
import io
import itertools
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError

import config
from eda import analysis as an
from etl import etl_pipeline
from etl.schema import AirQualityRecord
from ml import features as ml_features
from ml import pipeline as ml_pipeline
from ml import predict as ml_predict
from ml import train as ml_train

st.set_page_config(page_title="Pakistan Air Quality and Weather", page_icon="🌫️", layout="wide")

# =============================================================================== theme
# Colour themes ("accents") and light / dark mode. Pick them in the sidebar (Appearance) or with ?theme=Ocean in the link.
ACCENTS = {   # name -> accent on light, accent on dark, banner gradient start / end (dark enough for white text)
    "Ocean":  dict(light="#0E7490", dark="#38BDF8", b1="#0E7490", b2="#1D4ED8"),
    "Forest": dict(light="#15803D", dark="#4ADE80", b1="#15803D", b2="#0F766E"),
    "Sunset": dict(light="#C2410C", dark="#FB923C", b1="#C2410C", b2="#B91C1C"),
    "Violet": dict(light="#6D28D9", dark="#A78BFA", b1="#6D28D9", b2="#4338CA"),
    "Rose":   dict(light="#BE123C", dark="#FB7185", b1="#BE123C", b2="#9D174D"),
    "Slate":  dict(light="#334155", dark="#94A3B8", b1="#334155", b2="#0F172A"),
}
MODES = ["Auto", "Light", "Dark"]
LIGHT = dict(bg="#F2EFE6", card="#FBF9F3", card2="#EAE6DA", border="rgba(13,13,13,.22)", text="#0D0D0D", muted="#55534D",
             hover="#E6E2D5", sidebar="#ECE8DC", grid="rgba(13,13,13,.14)", ok="#15803D",
             ink="#0D0D0D", paper="#F2EFE6", rule="#0D0D0D")               # paper + ink
DARK = dict(bg="#0B0B0C", card="#121214", card2="#19191C", border="rgba(244,242,234,.22)", text="#F4F2EA", muted="#A8A59B",
            hover="#1D1D20", sidebar="#0F0F11", grid="rgba(244,242,234,.14)", ok="#5CCB8B",
            ink="#F4F2EA", paper="#0B0B0C", rule="#F4F2EA")                # ink on black
BASE_COLORS = ["#E4572E", "#17BEBB", "#F2B705", "#3A86FF", "#76B041", "#7D5BA6", "#FF006E", "#8D6E63", "#2E282A"]
CAT_COLORS = {"Good": "#3FA66B", "Moderate": "#E3C23C", "Unhealthy for Sensitive Groups": "#E58A3A",
              "Unhealthy": "#D9534F", "Very Unhealthy": "#8E5BB8", "Hazardous": "#7A2E45"}


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha})"


def mix(c1: str, c2: str, t: float) -> str:
    """Blend two hex colours (t=0 -> c1, t=1 -> c2)."""
    a, b = _rgb(c1), _rgb(c2)
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def system_prefers_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:   # older Streamlit versions
        return False


def build_palette(accent_name: str, dark: bool) -> dict:
    p = dict(DARK if dark else LIGHT)
    a = ACCENTS[accent_name]
    accent = a["dark"] if dark else a["light"]
    p.update(accent=accent, accent_soft=rgba(accent, .20 if dark else .13), accent_solid=accent, accent_text=accent if dark else mix(accent, "#0D0D0D", .15),   # a touch darker as text on paper
             on_accent="#0B0B0C" if dark else "#FFFFFF",                    # text that sits ON the accent colour
             banner1=accent, banner2=accent)
    p["shadow"] = f"6px 6px 0 {accent}"
    return p


# Web fonts. @import only works at the very top of a style sheet, so it is injected before everything else.
FONT_IMPORT = ("@import url('https://fonts.googleapis.com/css2?family=Anybody:wdth,wght@50..150,100..900"
               "&family=Inter:wght@400..800&family=JetBrains+Mono:wght@400..700&display=swap');")
TICKER = "AIR QUALITY  ●  WEATHER  ●  PAKISTAN  ●  PM2.5  ●  AQI  ●  ETL  ●  EDA  ●  SCIKIT-LEARN  ●  24 H FORECAST  ●  "


STATIC_CSS = """
:root { --fd: 'Anybody', 'Archivo Black', Impact, 'Arial Narrow', sans-serif;
        --fb: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
        --fm: 'JetBrains Mono', ui-monospace, 'Cascadia Mono', Consolas, monospace; }

/* ============================================================================================
   KINETIC TYPOGRAPHY. Type is the interface: huge uppercase variable-font headlines (Anybody:
   weight 100-900, width 50-150 %), mono micro-labels, hard-edged boxes and one loud accent colour.
   Things move: letters rise in and ripple, a ticker scrolls, numerals pop and stretch on hover.
   All motion stops for visitors who ask their system for reduced motion (see the end of this block).
   ============================================================================================ */
@keyframes kt-rise   { from { opacity: 0; transform: translateY(105%) rotate(6deg) scaleX(.3); }      /* transform only: no layout shift */
                       to   { opacity: 1; transform: none; } }
@keyframes kt-wave   { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-.045em); } }
@keyframes kt-marquee{ from { transform: translateX(0); } to { transform: translateX(-50%); } }
@keyframes kt-pop    { from { opacity: 0; transform: translateY(.45em) scale(.96); letter-spacing: .08em; }
                       to   { opacity: 1; transform: none; letter-spacing: -.02em; } }
@keyframes kt-slide  { from { opacity: 0; transform: translateX(-28px); } to { opacity: 1; transform: none; } }
@keyframes kt-nudge  { 0%, 100% { transform: translate(0, -50%); } 50% { transform: translate(5px, -50%); } }
@keyframes kt-stripes{ from { background-position: 0 0; } to { background-position: 28px 0; } }
@keyframes kt-bob    { 0%, 100% { transform: translateY(0) rotate(-4deg); } 50% { transform: translateY(-9px) rotate(4deg); } }
@keyframes kt-blink  { 50% { opacity: 0; } }
@keyframes kt-drift  { 0%, 100% { transform: translateX(0); } 50% { transform: translateX(-26px); } }
@keyframes kt-draw   { from { background-size: 0% .22em; } to { background-size: 100% .22em; } }

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--bg) !important; color: var(--text) !important; font-family: var(--fb) !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stHeader"] *, [data-testid="stToolbar"] * { color: var(--text) !important; }
.block-container { padding-top: 2rem; max-width: 1320px; }
[data-testid="stSidebar"] { background: var(--sidebar) !important; border-right: 2px solid var(--rule) !important; }
[data-testid="stSidebar"] * { color: var(--text); }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: var(--fd) !important; text-transform: uppercase; font-weight: 800;
  letter-spacing: -.01em; color: var(--text); }
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"] { color: var(--text); }
.stApp strong, .stApp b { font-weight: 800; }
.stApp [data-testid="stMarkdownContainer"] p, .stApp [data-testid="stMarkdownContainer"] li { font-family: var(--fb); }
[class*="st-key-card_"] [data-testid="stMarkdownContainer"] p > strong:only-child,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p > strong:only-child {
  display: inline-block; font-family: var(--fd); text-transform: uppercase; font-size: 1.1rem; font-weight: 850; letter-spacing: -.005em;
  font-stretch: 100%; transition: font-stretch .4s cubic-bezier(.2,.9,.2,1), letter-spacing .4s; }
[class*="st-key-card_"]:hover [data-testid="stMarkdownContainer"] p > strong:only-child { font-stretch: 120%; letter-spacing: .01em; }
.stApp [data-testid="stCaptionContainer"], .stApp small { color: var(--muted) !important; }
hr { border: 0 !important; height: 2px; background: var(--rule); }
[data-testid="stWidgetLabel"] p { font-family: var(--fm) !important; text-transform: uppercase; letter-spacing: .12em;
  font-size: .68rem !important; font-weight: 600; color: var(--muted) !important; }
.stApp ::selection { background: var(--accent); color: var(--on_accent); }

/* ---- sidebar navigation: type that widens and slides when you point at it */
[data-testid="stSidebar"] [role="radiogroup"] label { padding: .42rem .7rem; width: 100%; border-radius: 0;
  font-family: var(--fd); text-transform: uppercase; font-weight: 700; letter-spacing: .03em; font-stretch: 100%;
  transition: padding-left .25s cubic-bezier(.2,.9,.2,1), font-stretch .3s, background .2s, letter-spacing .3s; }
[data-testid="stSidebar"] [role="radiogroup"] label * { font-family: inherit; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { padding-left: 1.25rem; font-stretch: 125%; letter-spacing: .06em; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: var(--accent); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * { color: var(--on_accent) !important; }
[data-testid="stSidebar"] [role="radiogroup"][data-orientation="vertical"] [data-testid="stRadioOption"] > div > div:first-child { display: none; }
.st-key-mode [role="radiogroup"] { gap: .15rem !important; flex-wrap: nowrap !important; }
.st-key-mode [role="radiogroup"] label { width: auto; padding: .35rem .5rem; font-size: .8rem; }
.st-key-mode [role="radiogroup"] label:hover { padding-left: .5rem; font-stretch: 100%; }
[data-testid="stRadioOption"] > div > div:first-child { background: transparent !important; border: 2px solid var(--rule) !important;
  border-radius: 0 !important; box-shadow: none !important; }
[data-testid="stRadioOption"] > div > div:first-child > div { background: transparent !important; border-radius: 0 !important; }
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div { background: var(--accent) !important; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) > div > div:first-child { border-color: var(--on_accent) !important; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) > div > div:first-child > div { background: var(--on_accent) !important; }

/* ---- inputs: boxed, they jump out with a hard accent shadow when focused */
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"], [data-testid="stDateInputField"],
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"] {
  background: var(--card) !important; color: var(--text) !important; border: 1.5px solid var(--rule) !important;
  border-radius: 0 !important; box-shadow: none !important; transition: box-shadow .18s, transform .18s; }
[data-testid="stSelectbox"] [role="group"]:hover, [data-testid="stMultiSelect"] [role="group"]:hover, [data-testid="stDateInputField"]:hover,
[data-testid="stNumberInputContainer"]:hover, [data-testid="stSelectbox"] [role="group"]:focus-within,
[data-testid="stMultiSelect"] [role="group"]:focus-within, [data-testid="stDateInputField"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within { box-shadow: 4px 4px 0 var(--accent) !important; transform: translate(-2px, -2px); }
[data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input, [data-testid="stNumberInputField"],
[data-testid="stDateInputField"] [contenteditable], [data-baseweb="base-input"], .stTextInput input, .stNumberInput input, .stDateInput input {
  background: transparent !important; color: var(--text) !important; border: 0 !important; box-shadow: none !important;
  font-family: var(--fm) !important; font-size: .85rem !important; }
[data-testid="stSelectbox"] *, [data-testid="stMultiSelect"] *, [data-testid="stDateInputField"] *, [data-testid="stNumberInputContainer"] *,
[data-baseweb="select"] *, [data-baseweb="input"] * { color: var(--text); }
[data-testid="stSelectbox"] [role="group"] svg, [data-testid="stMultiSelect"] [role="group"] svg, [data-testid="stDateInputField"] svg,
[data-testid="stNumberInputContainer"] svg, [data-baseweb="select"] svg { fill: var(--text) !important; color: var(--text) !important; }
[data-testid="stNumberInputContainer"] button { background: transparent !important; }
[data-testid="stNumberInputContainer"] button:hover { background: var(--accent) !important; }
[data-testid="stNumberInputContainer"] button:hover svg { fill: var(--on_accent) !important; }
[role="listbox"], [data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="menu"], [data-baseweb="calendar"] {
  background: var(--card) !important; color: var(--text) !important; border: 0 !important; border-radius: 0 !important; }
div:has(> [role="listbox"]), [data-baseweb="popover"] > div { background: var(--card) !important; border-radius: 0 !important;
  border: 1.5px solid var(--rule) !important; box-shadow: 6px 6px 0 var(--accent) !important; }
[role="option"], [data-baseweb="popover"] li, [data-baseweb="calendar"] * { background-color: transparent !important; color: var(--text) !important;
  font-family: var(--fm); font-size: .85rem; }
[role="option"]:hover, [role="option"][data-focused="true"], [data-baseweb="popover"] li:hover { background-color: var(--accent) !important; border-radius: 0 !important; }
[role="option"]:hover *, [role="option"][data-focused="true"] *, [data-baseweb="popover"] li:hover * { color: var(--on_accent) !important; }
[data-baseweb="calendar"] [aria-selected="true"], [data-baseweb="calendar"] [aria-selected="true"] * {
  background-color: var(--accent) !important; color: var(--on_accent) !important; }
[data-tag], [data-baseweb="tag"] { background: var(--accent) !important; border-radius: 0 !important; box-shadow: none !important; }
[data-tag] *, [data-baseweb="tag"] span, [data-baseweb="tag"] svg { color: var(--on_accent) !important; fill: var(--on_accent) !important;
  font-family: var(--fm); font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }

/* ---- buttons: solid ink, the accent floods in from the left on hover */
.stButton > button, .stDownloadButton > button {
  background: linear-gradient(var(--accent), var(--accent)) no-repeat left / 0% 100%, var(--ink) !important;
  color: var(--paper) !important; border: 2px solid var(--ink) !important; border-radius: 0 !important;
  font-family: var(--fd) !important; font-weight: 800 !important; text-transform: uppercase; letter-spacing: .08em;
  font-stretch: 100%; padding: .55rem 1.4rem; transition: background-size .35s cubic-bezier(.2,.9,.2,1), letter-spacing .3s, font-stretch .3s, transform .2s, box-shadow .2s; }
.stButton > button *, .stDownloadButton > button * { color: var(--paper) !important; font-family: inherit !important; }
.stButton > button:hover, .stDownloadButton > button:hover { background-size: 100% 100%, auto !important; letter-spacing: .14em; font-stretch: 125%;
  transform: translate(-2px, -2px); box-shadow: 4px 4px 0 var(--ink); }
.stButton > button:hover *, .stDownloadButton > button:hover * { color: var(--on_accent) !important; }
.stButton > button:active, .stDownloadButton > button:active { transform: translate(1px, 1px); box-shadow: none; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }

/* ---- expander, code, sliders, progress */
[data-testid="stExpander"] { background: var(--card); border: 1.5px solid var(--rule) !important; border-radius: 0; }
[data-testid="stExpander"] details { border: 0 !important; }
[data-testid="stExpander"] summary { font-family: var(--fd); text-transform: uppercase; font-weight: 800; letter-spacing: .04em; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--text) !important; }
[data-testid="stExpander"] summary:hover { background: var(--accent_soft); }
code, pre, [data-testid="stCode"] { background: var(--card2) !important; color: var(--text) !important; border-radius: 0; font-family: var(--fm) !important; }
pre, [data-testid="stCode"] pre { border-left: 5px solid var(--accent); }
[data-testid="stSlider"] [data-orientation="horizontal"][style*="relative"] > div:first-child { height: 5px !important; border-radius: 0 !important; }
[data-testid="stSlider"] [style*="position: absolute"][data-rac] { background: var(--accent) !important; border: 2px solid var(--ink) !important;
  border-radius: 0 !important; box-shadow: 3px 3px 0 var(--ink) !important; }
[data-testid="stSliderThumbValue"] p, [data-testid="stSliderTickBar"] p { color: var(--text) !important; font-family: var(--fm) !important; font-size: .72rem !important; }
[data-testid="stProgressBarTrack"] { background: transparent !important; border: 1.5px solid var(--rule); border-radius: 0 !important;
  height: 14px !important; overflow: hidden; }
[data-testid="stProgressBarTrack"] > div { border-radius: 0 !important; background-color: var(--accent) !important;
  background-image: repeating-linear-gradient(135deg, transparent 0 9px, rgba(0,0,0,.22) 9px 14px) !important;
  background-size: 28px 28px; animation: kt-stripes .9s linear infinite; }

/* ---- cards and KPI tiles: hard edges; the accent shadow appears on hover */
[class*="st-key-card_"] { background: var(--card); border: 1.5px solid var(--rule); border-radius: 0; padding: 1.1rem 1.3rem .7rem;
  transition: box-shadow .2s; }
[class*="st-key-card_"]:hover { box-shadow: 6px 6px 0 var(--accent); }
.kpi { position: relative; background: var(--card); border: 1.5px solid var(--rule); padding: 14px 18px 12px; height: 100%;
  transition: transform .22s cubic-bezier(.2,.9,.2,1), box-shadow .22s; }
.kpi:hover { transform: translate(-3px, -3px); box-shadow: 6px 6px 0 var(--accent); }
.kpi .l { font-family: var(--fm); text-transform: uppercase; letter-spacing: .1em; font-size: .68rem; color: var(--muted); font-weight: 600; }
.kpi .v { font-family: var(--fd); font-size: clamp(1.5rem, 2.3vw, 2.4rem); font-weight: 800; line-height: 1.08; letter-spacing: -.02em;
  font-stretch: 100%; overflow-wrap: anywhere; animation: kt-pop .7s cubic-bezier(.2,.9,.2,1) both;
  transition: font-stretch .35s cubic-bezier(.2,.9,.2,1), font-weight .35s, color .2s; }
.kpi:hover .v { font-stretch: 118%; font-weight: 900; }
.kpi .s { font-size: .76rem; color: var(--muted); margin-top: 2px; }
.stApp .kpi.accent { background: var(--accent); border-color: var(--rule); }
.stApp .kpi.accent .l, .stApp .kpi.accent .s { color: var(--on_accent) !important; opacity: .85; }
.stApp .kpi.accent .v { color: var(--on_accent); }
.stApp .kpi.accent:hover { box-shadow: 6px 6px 0 var(--ink); }

/* ---- page hero: the headline is the page */
.kt-hero { position: relative; overflow: hidden; border-top: 4px solid var(--rule); padding: 14px 0 0; margin-bottom: 1.6rem; }
.kt-hero::after { content: attr(data-n); position: absolute; right: 0; top: -.12em; font-family: var(--fd); font-weight: 900;
  font-size: clamp(6rem, 17vw, 14rem); line-height: 1; color: transparent; -webkit-text-stroke: 1.5px var(--rule); opacity: .16;
  pointer-events: none; animation: kt-drift 9s ease-in-out infinite; }
.kt-eyebrow { display: flex; gap: 14px; font-family: var(--fm); font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); font-weight: 600; }
.kt-eyebrow span:first-child { color: var(--accent_text); font-weight: 800; }
.stApp .kt-hero h1.kt-title { position: relative; z-index: 1; margin: .18em 0 .1em; padding: 0; font-family: var(--fd) !important; text-transform: uppercase;
  font-weight: 850; line-height: .94; letter-spacing: -.025em; font-size: clamp(2.6rem, 6.2vw, 5.6rem); color: var(--text); }
.stApp .kt-hero h1.kt-title.long { font-size: clamp(2rem, 4.5vw, 3.9rem); }
.kt-hero [data-testid="stHeaderActionElements"], .kt-hero h1 a { display: none !important; }   /* no auto anchor-link icon on the headline */
.kt-title .w { display: inline-block; white-space: nowrap; margin-right: .22em; }
.kt-title .c { display: inline-block; font-stretch: 100%; font-weight: 850; will-change: transform;
  animation: kt-rise .85s cubic-bezier(.2,.9,.2,1) calc(var(--i) * 42ms) both, kt-wave 4.8s ease-in-out calc(1.6s + var(--i) * 110ms) infinite;
  transition: font-stretch .3s cubic-bezier(.2,.9,.2,1), color .2s, margin .3s; }
.kt-title .c:hover { font-stretch: 140%; color: var(--accent_text); margin: 0 .04em; animation-play-state: running, paused; }
.stApp .kt-hero .sub { position: relative; z-index: 1; font-family: var(--fm); font-size: .88rem; color: var(--muted) !important; max-width: 70ch; }
.kt-hero .sub::after { content: "_"; margin-left: 2px; color: var(--accent_text); animation: kt-blink 1s steps(1) infinite; }
.chips { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.stApp .chip-h { font-family: var(--fm); font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; padding: 5px 11px;
  border: 1.5px solid var(--rule); background: var(--card); color: var(--muted) !important; transition: transform .2s, background .2s; }
.stApp .chip-h b { color: var(--text); font-weight: 800; }
.stApp .chip-h:hover { transform: translateY(-3px); }
.stApp .chip-h.hl { background: var(--accent); border-color: var(--rule); color: var(--on_accent) !important; }
.stApp .chip-h.hl b { color: var(--on_accent); }
.kt-ticker { position: relative; z-index: 1; margin-top: 18px; overflow: hidden; background: var(--accent); border-block: 2px solid var(--rule); }
.kt-track { display: flex; width: max-content; animation: kt-marquee 32s linear infinite; }
.kt-track span { flex: none; padding: 7px 0; font-family: var(--fd); font-weight: 800; text-transform: uppercase; font-size: .85rem;
  letter-spacing: .16em; white-space: pre; color: var(--on_accent); }
.kt-ticker:hover .kt-track { animation-play-state: paused; }
.kt-hero .scale { margin-top: 18px; }
.stApp .kt-hero .scale-labels { color: var(--muted) !important; font-family: var(--fm); text-transform: uppercase; letter-spacing: .06em; }
.scale { display: flex; height: 12px; overflow: hidden; border: 1.5px solid var(--rule); }
.scale div { flex: 1; transition: flex .35s cubic-bezier(.2,.9,.2,1); }
.scale div:hover { flex: 2.4; }
.scale-labels { display: flex; justify-content: space-between; font-size: .66rem; margin-top: 6px; }

/* ---- pipeline stepper: outlined numerals fill with colour */
.stepper { display: grid; grid-template-columns: repeat(4, 1fr); gap: 22px; margin: .4rem 0 1.5rem; }
.step { position: relative; overflow: visible; background: var(--card); border: 1.5px solid var(--rule); padding: 14px 16px 12px;
  transition: transform .22s cubic-bezier(.2,.9,.2,1), box-shadow .22s; }
.step:hover { transform: translate(-3px, -3px); box-shadow: 6px 6px 0 var(--accent); }
.step:not(:last-child)::after { content: "\\203A"; position: absolute; right: -19px; top: 50%; font-family: var(--fd); font-weight: 900;
  font-size: 1.7rem; color: var(--accent_text); animation: kt-nudge 1.4s ease-in-out infinite; }
.step .n { position: absolute; top: 4px; right: 12px; font-family: var(--fd); font-weight: 900; font-size: 3.3rem; line-height: 1;
  color: transparent; -webkit-text-stroke: 1.5px var(--rule); transition: color .25s, -webkit-text-stroke-color .25s, font-stretch .3s; font-stretch: 100%; }
.step:hover .n { color: var(--accent); -webkit-text-stroke-color: var(--accent); font-stretch: 125%; }
.step .t { font-family: var(--fm); text-transform: uppercase; letter-spacing: .12em; font-size: .7rem; font-weight: 700; color: var(--muted); }
.step .m { font-family: var(--fd); font-size: clamp(1.5rem, 2.2vw, 2.3rem); font-weight: 850; line-height: 1.1; letter-spacing: -.02em; margin-top: 6px;
  animation: kt-pop .7s cubic-bezier(.2,.9,.2,1) both; }
.step .s { font-size: .76rem; color: var(--muted); }
@media (max-width: 900px) { .stepper { grid-template-columns: repeat(2, 1fr); } .step::after { display: none; } }

/* ---- section titles, findings, empty state, chips, tables */
.section { margin: 1.9rem 0 .7rem; border-top: 3px solid var(--rule); padding-top: .65rem; }
.section h3 { margin: 0; font-family: var(--fd) !important; text-transform: uppercase; font-weight: 900; line-height: 1;
  font-size: clamp(1.4rem, 2.6vw, 2.2rem); letter-spacing: -.02em; font-stretch: 100%;
  transition: font-stretch .45s cubic-bezier(.2,.9,.2,1), letter-spacing .45s; }
.section:hover h3 { font-stretch: 130%; letter-spacing: .01em; }
.stApp .section p { color: var(--muted); font-family: var(--fm); font-size: .76rem; margin: .4rem 0 0; }
.callout { border-left: 6px solid var(--accent); background: var(--accent_soft); padding: 11px 16px; margin: .5rem 0 .8rem; font-size: .93rem;
  animation: kt-slide .6s cubic-bezier(.2,.9,.2,1) both; }
.empty { border: 2px dashed var(--rule); background: var(--card); padding: 44px 24px; text-align: center; margin-top: 1rem; }
.empty .ic { font-size: 2.2rem; display: inline-block; animation: kt-bob 2.4s ease-in-out infinite; }
.empty .tt { font-family: var(--fd); text-transform: uppercase; font-weight: 900; font-size: clamp(1.5rem, 3vw, 2.4rem); letter-spacing: -.02em; margin: .3rem 0; }
.empty .tx { color: var(--muted); max-width: 640px; margin: 0 auto; }
.chip { display: inline-block; padding: 3px 10px; font-family: var(--fm); font-size: .68rem; text-transform: uppercase; letter-spacing: .08em;
  font-weight: 700; border: 1.5px solid var(--rule); background: var(--card); color: var(--muted); }
.stApp .chip.ok { color: var(--ok); border-color: var(--ok); }
.pill { display: inline-block; padding: 2px 9px; font-family: var(--fm); font-size: .68rem; text-transform: uppercase; font-weight: 700;
  background: var(--accent); color: var(--on_accent); }
.tbl-wrap { overflow: auto; max-height: 460px; border: 1.5px solid var(--rule); background: var(--card); }
table.tbl { width: 100%; border-collapse: collapse; font-size: .82rem; }
.tbl th { position: sticky; top: 0; background: var(--card); color: var(--text); text-align: left !important; padding: 9px 12px;
  font-family: var(--fm); font-size: .66rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; white-space: nowrap;
  border-bottom: 2px solid var(--rule); }
.tbl td { padding: 7px 12px; border-top: 1px solid var(--border); color: var(--text); white-space: nowrap; font-family: var(--fm); font-size: .78rem; }
.tbl td:first-child { font-family: var(--fb); font-weight: 700; }
.tbl tr { transition: background .15s; }
.tbl tr:hover td { background: var(--accent_soft); }

/* ---- reduced motion: no animation, no sliding, no growing */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .kt-title .c { opacity: 1 !important; transform: none !important; }
}
"""

# ---- session state: accent from ?theme=..., mode Auto/Light/Dark
if "accent" not in st.session_state:
    wanted = str(st.query_params.get("theme", "")).capitalize()
    st.session_state["accent"] = wanted if wanted in ACCENTS else "Ocean"
if "mode" not in st.session_state:
    st.session_state["mode"] = "Auto"
ACCENT = st.session_state["accent"] if st.session_state["accent"] in ACCENTS else "Ocean"
DARK_MODE = st.session_state["mode"] == "Dark" or (st.session_state["mode"] == "Auto" and system_prefers_dark())
P = build_palette(ACCENT, DARK_MODE)
COLORWAY = [P["accent"], *BASE_COLORS]
px.defaults.color_discrete_sequence = COLORWAY      # charts built with px use the theme colours
_vars = ";".join(f"--{k}:{v}" for k, v in P.items())
st.markdown(f"<style>{FONT_IMPORT}:root{{{_vars}}}{STATIC_CSS}</style>", unsafe_allow_html=True)
try:
    st.logo(str(config.BASE_DIR / "assets" / "logo.svg"), size="large")
except Exception:       # older Streamlit versions have no st.logo, or the file is missing
    pass

_ids = itertools.count()   # unique widget / chart keys, restarts on every script run


# =============================================================================== data
def ensure_data() -> None:
    """On a fresh machine there is no cleaned CSV yet: run the ETL (live API call)."""
    if config.PROCESSED_PATH.exists() and config.ETL_REPORT_PATH.exists():
        return
    with st.spinner("No processed data yet — running the ETL pipeline (live API calls, about a minute)…"):
        try:
            etl_pipeline.run("api", config.settings.past_days)
        except Exception as exc:
            empty_state("No data yet", f"Could not build the dataset: {exc}. Add your free OpenWeather key to .env "
                        "(see README), check the internet connection, or run python etl/etl_pipeline.py in a terminal and reload.")
            st.stop()


@st.cache_data(show_spinner="Loading data…")
def load_data(_mtime: float) -> pd.DataFrame:
    return an.load_clean_data()


@st.cache_data
def load_report(_mtime: float) -> dict:
    return json.loads(config.ETL_REPORT_PATH.read_text(encoding="utf-8"))




# =============================================================================== UI helpers
def card():
    return st.container(key=f"card_{next(_ids)}")


def kpi(col, label: str, value, sub: str = "", accent: bool = False) -> None:
    col.markdown(f'<div class="kpi{" accent" if accent else ""}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub or "&nbsp;"}</div></div>', unsafe_allow_html=True)


def callout(text: str) -> None:
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def html_table(df: pd.DataFrame, max_rows: int | None = None) -> None:
    view = (df.head(max_rows) if max_rows else df).copy()
    for col in view.select_dtypes("floating").columns:
        view[col] = view[col].round(2)
    st.markdown(f'<div class="tbl-wrap">{view.to_html(classes="tbl", index=False, border=0, na_rep="–")}</div>',
                unsafe_allow_html=True)


def section(title: str, caption: str = "") -> None:
    cap = f"<p>{caption}</p>" if caption else ""
    st.markdown(f'<div class="section"><h3>{title}</h3>{cap}</div>', unsafe_allow_html=True)


def finding(text: str) -> None:
    callout(f"<b>Finding.</b> {text}")


def empty_state(title: str, text: str, icon: str = "🌫️") -> None:
    st.markdown(f'<div class="empty"><div class="ic">{icon}</div><div class="tt">{title}</div>'
                f'<div class="tx">{text}</div></div>', unsafe_allow_html=True)


def chip(text: str, ok: bool = False) -> str:
    return f'<span class="chip{" ok" if ok else ""}">{text}</span>'


def std_chips() -> list[tuple[str, str, bool]]:
    """Header chips shown on every page: (label, value, highlighted)."""
    d = DF
    return [("Cities", str(d["city"].nunique()), True), ("Records", f"{len(d):,}", False),
            ("Period", f"{d['timestamp'].min():%d %b} – {d['timestamp'].max():%d %b %Y}", False),
            ("Last run", f"{pd.Timestamp(ETL['generated_at']):%d %b, %H:%M}", False)]


def page_header(title: str, subtitle: str = "", chips: list | None = None, scale: bool = False) -> None:
    """Kinetic hero: page number + name, a headline whose letters animate, a subtitle, info chips (chips=[] hides them)
    and a scrolling ticker band. Purely presentational; the motion is CSS and stops for 'reduced motion'."""
    chips = std_chips() if chips is None else chips
    chip_html = "".join(f'<span class="chip-h{" hl" if hl else ""}">{lab} <b>{val}</b></span>' for lab, val, hl in chips)
    scale_html = ""
    if scale:
        bars = "".join(f'<div style="background:{c}"></div>' for c in CAT_COLORS.values())
        scale_html = (f'<div class="scale">{bars}</div><div class="scale-labels"><span>Good</span><span>Moderate</span>'
                      f'<span>Sensitive groups</span><span>Unhealthy</span><span>Very unhealthy</span><span>Hazardous</span></div>')
    n = PAGES.index(page) + 1 if page in PAGES else 0
    i, words = 0, []
    for word in title.split(" "):                                            # one span per letter, so each can move on its own
        letters = []
        for ch in word:
            letters.append(f'<span class="c" style="--i:{i}" aria-hidden="true">{_esc(ch)}</span>')
            i += 1
        i += 1
        words.append(f'<span class="w">{"".join(letters)}</span>')
    long_cls = " long" if len(title) > 22 else ""
    ticker = f'<div class="kt-ticker" aria-hidden="true"><div class="kt-track"><span>{TICKER * 3}</span><span>{TICKER * 3}</span></div></div>'
    st.markdown(
        f'<div class="kt-hero" data-n="{n:02d}"><div class="kt-eyebrow"><span>{n:02d} / {len(PAGES):02d}</span><span>{_esc(page)}</span></div>'
        f'<h1 class="kt-title{long_cls}" aria-label="{_esc(title)}">{" ".join(words)}</h1><div class="sub">{subtitle}</div>'
        f'<div class="chips">{chip_html}</div>{scale_html}{ticker}</div>', unsafe_allow_html=True)


def stepper(report: dict) -> None:
    """The four ETL steps with the row counts of the last run."""
    ex, tr, ld = report["extract"], report["transform"], report["load"]
    v = tr["validation"]
    steps = [
        ("Extract", f"{tr['rows_in']:,}", f"rows · {ex['origin']}"),
        ("Transform", f"{tr['duplicates']['removed']:,}", f"duplicates removed · {tr['missing_before_total']:,} gaps filled"),
        ("Validate", f"{v['rows_valid']:,}", f"passed · {v['rows_rejected']:,} rejected"),
        ("Load", f"{ld['final_rows']:,}", "rows in the CSV" + (" and SQLite" if ld.get("sqlite_table") else "")),
    ]
    html = "".join(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div><div class="m">{m}</div>'
                   f'<div class="s">{sub}</div></div>' for i, (t, m, sub) in enumerate(steps, 1))
    st.markdown(f'<div class="stepper">{html}</div>', unsafe_allow_html=True)


def heat_ramp() -> list[str]:
    """Three-stop colour ramp built from the current accent (for heat-maps)."""
    return [mix(P["card"], P["accent"], .1), mix(P["card"], P["accent"], .55), P["accent"]]


def label(v: str) -> str:
    return an.LABELS.get(v, v)


def style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_dark" if DARK_MODE else "plotly_white", height=height, colorway=COLORWAY,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=P["text"], size=12),
        margin=dict(l=8, r=8, t=28, b=8), legend_title_text="",
        hoverlabel=dict(bgcolor=P["ink"], font_color=P["paper"], bordercolor=P["accent"], font_family="JetBrains Mono, monospace"))
    fig.update_xaxes(gridcolor=P["grid"], zerolinecolor=P["grid"], linecolor=P["border"], title_text="")
    fig.update_yaxes(gridcolor=P["grid"], zerolinecolor=P["grid"], linecolor=P["border"])
    return fig


def show(fig: go.Figure, height: int = 340) -> None:
    st.plotly_chart(style(fig, height), width="stretch", theme=None, config={"displayModeBar": False},
                    key=f"chart{next(_ids)}")


def line_fig(s: pd.Series, ylabel: str = "", color: str | None = None) -> go.Figure:
    fig = px.line(x=s.index, y=s.values, labels={"y": ylabel})
    fig.update_traces(line=dict(color=color or P["accent"], width=2.4))
    return fig


def bar_fig(s: pd.Series, ylabel: str = "", horizontal: bool = False, color: str | None = None) -> go.Figure:
    color = color or P["accent"]
    if horizontal:
        fig = px.bar(x=s.values, y=s.index.astype(str), orientation="h", labels={"x": ylabel, "y": ""})
        fig.update_xaxes(title_text=ylabel)
    else:
        fig = px.bar(x=s.index.astype(str), y=s.values, labels={"y": ylabel})
    fig.update_traces(marker_color=color)
    return fig


def titled(title: str, note: str = "") -> None:
    st.markdown(f"**{title}**")
    if note:
        st.caption(note)


def temporal(d: pd.DataFrame, var: str, by: str) -> pd.Series:
    if by == "hour":
        return d.groupby("hour")[var].mean()
    if by == "dow":
        return d.groupby("day_of_week")[var].mean().reindex(an.DAY_ORDER).dropna()
    return d.groupby("date")[var].mean()


# data is loaded here (after the UI helpers, because a failure shows the empty-state card)
ensure_data()
DF = load_data(config.PROCESSED_PATH.stat().st_mtime)
ETL = load_report(config.ETL_REPORT_PATH.stat().st_mtime)


# =============================================================================== sidebar
PAGES = ["Overview", "ETL pipeline", "EDA", "Air quality", "Weather", "Cities", "Data",
         "ML pipeline", "Model results", "Forecast", "DL pipeline", "Tuning & MLflow", "DL results", "About"]
ICONS = {"Overview": "dashboard", "ETL pipeline": "account_tree", "EDA": "insights", "Air quality": "air",
         "Weather": "partly_cloudy_day", "Cities": "location_city", "Data": "table_view",
         "ML pipeline": "model_training", "Model results": "analytics", "Forecast": "query_stats",
         "DL pipeline": "neurology", "Tuning & MLflow": "tune", "DL results": "monitoring", "About": "info"}
page = st.sidebar.radio("Page", PAGES, format_func=lambda p: f":material/{ICONS[p]}: {p}", label_visibility="collapsed")

if page in ("ETL pipeline", "ML pipeline", "Model results", "Forecast", "DL pipeline", "Tuning & MLflow", "DL results", "About"):
    df, df_dates, var = DF, DF, "aqi"
else:
    st.sidebar.divider()
    st.sidebar.markdown("**Filters**")
    all_cities = sorted(DF["city"].unique())
    sel_cities = st.sidebar.multiselect("Cities", all_cities, default=all_cities)
    d_min, d_max = DF["date"].min().date(), DF["date"].max().date()
    date_range = st.sidebar.date_input("Date range", value=(d_min, d_max), min_value=d_min, max_value=d_max)
    var = st.sidebar.selectbox("Pollutant", an.available(DF, list(config.POLLUTANTS)), format_func=label)
    df_dates = DF
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        df_dates = DF[(DF["date"] >= pd.Timestamp(date_range[0])) & (DF["date"] <= pd.Timestamp(date_range[1]))]
    df = df_dates[df_dates["city"].isin(sel_cities)]
    st.sidebar.caption(f"{len(df):,} of {len(DF):,} hourly records selected")
    if df.empty:
        st.warning("No records match the current filters. Choose at least one city and a valid date range.")
        st.stop()


# ---- Appearance options (visible on every page)
st.sidebar.divider()
st.sidebar.markdown("**Appearance**")
st.sidebar.selectbox("Colour theme", list(ACCENTS), key="accent",
                     help="Changes the accent colour of the banner, buttons, cards and charts. "
                          "It can also come from the link, e.g. http://localhost:8501/?theme=Forest")
st.sidebar.radio("Mode", MODES, key="mode", horizontal=True,
                 help="Auto follows Streamlit's own setting (top-right menu > Settings > Theme). Light and Dark force a mode.")
st.sidebar.markdown(chip("API key loaded", ok=True) if config.openweather_key() else chip("Keyless provider"),
                    unsafe_allow_html=True)


# =============================================================================== pages
def page_overview() -> None:
    page_header("Pakistan air quality and weather",
                "Hourly pollution and weather for Pakistani cities. Phase 01: ETL and EDA. Phase 02: scikit-learn forecast. Phase 03: PyTorch and MLflow.", scale=True)
    stepper(ETL)
    if ml_ready():
        section("Phase 02: forecast model", f"PM2.5 {config.HORIZON_HOURS} hours ahead. Details on the ML pipeline, Model results and Forecast pages.")
        ml_stepper(get_ml_report())
    if dl_ready():
        section("Phase 03: PyTorch model", f"The same {config.HORIZON_HOURS}-hour forecast with a neural network, tuned with Optuna and tracked in MLflow.")
        dl_stepper(get_dl_report())
    by_city = df.groupby("city")["aqi"].mean()
    c = st.columns(4)
    kpi(c[0], "Hourly records", f"{len(df):,}", f"{df['city'].nunique()} cities", accent=True)
    kpi(c[1], "Average AQI", f"{df['aqi'].mean():.0f}", "from PM2.5, US EPA scale")
    kpi(c[2], "Highest AQI", f"{df['aqi'].max():.0f}", f"{df.loc[df['aqi'].idxmax(), 'city']}")
    kpi(c[3], "Unhealthy hours", f"{100 * (df['aqi'] >= 151).mean():.1f}%", "AQI 151 or more")
    st.write("")
    c = st.columns(4)
    kpi(c[0], "Most polluted city", by_city.idxmax(), f"mean AQI {by_city.max():.0f}")
    kpi(c[1], "Cleanest city", by_city.idxmin(), f"mean AQI {by_city.min():.0f}")
    kpi(c[2], "Average PM2.5", f"{df['pm2_5'].mean():.1f}", "µg/m³")
    kpi(c[3], "Average temperature", f"{df['temperature'].mean():.1f} °C", f"humidity {df['humidity'].mean():.0f}%")
    st.write("")

    with card():
        titled("Daily average AQI by city")
        s = df.groupby(["date", "city"])["aqi"].mean().reset_index()
        show(px.line(s, x="date", y="aqi", color="city", labels={"aqi": "AQI"}), 360)

    a, b = st.columns(2)
    with a, card():
        titled("Share of hours in each AQI category")
        cats = df["aqi_category"].value_counts().reindex(config.AQI_CATEGORIES).fillna(0).reset_index()
        cats.columns = ["category", "hours"]
        fig = px.pie(cats, names="category", values="hours", hole=.58, color="category", color_discrete_map=CAT_COLORS)
        fig.update_traces(textinfo="percent", marker=dict(line=dict(color=P["card"], width=2)))
        show(fig, 320)
    with b, card():
        titled("Mean AQI by city")
        show(bar_fig(by_city.sort_values(), "AQI", horizontal=True), 320)

    a, b = st.columns(2)
    with a, card():
        titled(f"{label(var)} — daily average")
        show(line_fig(temporal(df, var, "date"), label(var)), 300)
    with b, card():
        titled(f"{label(var)} — by hour of day")
        show(line_fig(temporal(df, var, "hour"), label(var)), 300)

    with card():
        titled("Latest reading per city")
        last = df.sort_values("timestamp").groupby("city").tail(1)
        t = last[["city", "timestamp", "aqi", "aqi_category", "pm2_5", "pm10", "temperature", "humidity", "wind_speed"]]
        html_table(t.sort_values("aqi", ascending=False))
        st.write("")


def page_etl() -> None:
    page_header("ETL pipeline", "Extract from the API, transform and validate with pandas and Pydantic, load to CSV.",
                [("Source", ETL["extract"]["origin"], True), ("Rows", f"{ETL['transform']['rows_in']:,} → {ETL['load']['final_rows']:,}", False),
                 ("Last run", f"{pd.Timestamp(ETL['generated_at']):%d %b, %H:%M}", False)])
    ex, tr, ld, q = ETL["extract"], ETL["transform"], ETL["load"], ETL["quality"]
    v, dup = tr["validation"], tr["duplicates"]

    stepper(ETL)
    st.caption(f"Report generated {ETL['generated_at']} · data from {ETL['date_range']['start']} to {ETL['date_range']['end']}")
    st.write("")

    with card():
        titled("Run the pipeline now", "Calls the APIs live, then re-cleans and re-loads. Safe to repeat: the CSV is overwritten, never appended.")
        a, b, c3 = st.columns([2, 2, 1])
        mode = a.radio("Source", ["Live API call", "Saved raw copy"], horizontal=True, label_visibility="collapsed")
        days = b.slider("Days of history", 1, config.MAX_PAST_DAYS, config.settings.past_days)
        if c3.button("Run ETL"):
            buf = io.StringIO()
            with st.spinner("Running ETL…"), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                try:
                    etl_pipeline.run("api" if mode == "Live API call" else "saved", days)
                except Exception as exc:
                    print(f"ERROR: {exc}")
            st.session_state["etl_log"] = buf.getvalue()
            st.cache_data.clear()
            st.rerun()
        if st.session_state.get("etl_log"):
            st.code(st.session_state["etl_log"], language="text")
        st.write("")

    a, b = st.columns(2)
    with a, card():
        titled("1 · Extract")
        key_txt = ("configured (OPENWEATHER_API_KEY, read from .env by pydantic-settings)" if ex["api_key_configured"]
                   else "not set (keyless provider in use)")
        items = [("Source", ex["origin"]), ("Air-quality provider", ex["air_provider"]),
                 ("Weather provider", ex["weather_provider"])]
        items += [(f"{k} endpoint", v) for k, v in ex.get("endpoints", {}).items()]
        items += [("Cities", ", ".join(ex["cities"])), ("API key", key_txt),
                  ("Rows × columns", f"{ex['original_rows']:,} × {ex['original_columns']}")]
        html_table(pd.DataFrame(items, columns=["Item", "Value"]))
        st.write("")
        if ex.get("query_parameters"):
            titled("Query parameters")
            html_table(pd.DataFrame({"Parameter": list(ex["query_parameters"]),
                                     "Meaning / value": [str(x) for x in ex["query_parameters"].values()]}))
        if ex.get("fallback_reason"):
            st.warning(f"The API was unavailable, so the saved raw copy was used: {ex['fallback_reason']}")
        st.caption(ex["attribution"])
        st.write("")
    with b, card():
        titled("2 · Transform — what was done")
        for i, t in enumerate(tr["transformations"], 1):
            st.markdown(f"{i}. {t}")
        st.write("")
        titled("Rows before and after")
        fig = px.bar(x=[tr["rows_in"], dup["remaining"], v["rows_valid"], ld["final_rows"]],
                     y=["Extracted", "After duplicates", "After validation", "Loaded"], orientation="h")
        fig.update_traces(marker_color=P["accent"])
        fig.update_yaxes(autorange="reversed", title_text="")
        show(fig, 220)

    a, b = st.columns(2)
    with a, card():
        titled("Missing values before and after cleaning")
        miss = pd.DataFrame({"column": list(tr["missing_before"]), "before": list(tr["missing_before"].values())})
        miss["after"] = miss["column"].map(tr["missing_after"])
        html_table(miss[(miss["before"] > 0) | (miss["after"] > 0)] if (miss[["before", "after"]].sum().sum() > 0)
                   else pd.DataFrame({"result": ["No missing values in this run"]}))
        if tr["missing_decisions"]:
            st.caption("; ".join(f"{k}: {v_}" for k, v_ in tr["missing_decisions"].items()))
        st.write("")
    with b, card():
        titled("Data-quality scores")
        for name, key in [("Completeness", "completeness_pct"), ("Validity", "validity_pct"),
                          ("Uniqueness", "uniqueness_pct"), ("Overall", "overall_quality_pct")]:
            st.progress(min(max(q[key] / 100, 0.0), 1.0), text=f"{name}: {q[key]:.2f}%")

    with card():
        titled("3 · Validate with Pydantic", "Constraints declared in etl/schema.py (AirQualityRecord).")
        html_table(pd.DataFrame({"Field": list(v["rules"]), "Constraint": list(v["rules"].values()),
                                 "Rejections": [sum(n for k, n in v["errors_by_constraint"].items() if k.startswith(f + ":")) for f in v["rules"]]}))
        st.write("")
        titled("Rejected records")
        if config.REJECTED_PATH.exists():
            rej = pd.read_csv(config.REJECTED_PATH)
            html_table(rej[["city", "timestamp", "rejection_reason", "failed_constraint"]], 50)
        else:
            callout("No rows were rejected in this run. Try the validator below to see a record being rejected.")
        st.write("")

    with card():
        titled("Try the validator", "Change a value and see whether the model accepts the record and which constraint it breaks.")
        c = st.columns(4)
        humidity = c[0].number_input("Humidity (%)", value=60.0, step=5.0)
        wind_dir = c[1].number_input("Wind direction (°)", value=180.0, step=10.0)
        temp = c[2].number_input("Temperature (°C)", value=18.0, step=1.0)
        pm25 = c[3].number_input("PM2.5 (µg/m³)", value=85.0, step=5.0)
        rec = {"timestamp": pd.Timestamp("2026-12-01 08:00"), "city": "Lahore", "latitude": 31.52, "longitude": 74.36,
               "pm10": 140.0, "pm2_5": pm25, "carbon_monoxide": 700.0, "nitrogen_dioxide": 40.0, "sulphur_dioxide": 12.0,
               "ozone": 55.0, "dust": 20.0, "temperature": temp, "humidity": humidity, "precipitation": 0.0,
               "wind_speed": 6.0, "wind_direction": wind_dir, "pressure": 1016.0}
        try:
            AirQualityRecord.model_validate(rec)
            callout("Accepted: every field is inside its allowed range.")
        except ValidationError as exc:
            for e in exc.errors():
                callout(f"Rejected: <b>{e['loc'][0]}</b> — {e['msg']} (got {e['input']}); constraint type <code>{e['type']}</code>")
        st.write("")

    with card():
        titled("4 · Load")
        rows = [("Cleaned CSV", ld["csv_path"]), ("Rows written", f"{ld['final_rows']:,}"),
                ("Rows after read_csv reload", f"{ld['reloaded_rows']:,}"),
                ("Duplicate (city, timestamp) keys after reload", ld["duplicate_keys_after_reload"])]
        if ld.get("sqlite_table"):
            rows.append((f"SQLite table '{ld['sqlite_table']}'", f"{ld['sqlite_rows']:,} rows"))
        rows.append(("Status", ld["status"]))
        html_table(pd.DataFrame(rows, columns=["Item", "Value"]))
        st.caption("to_csv(index=False) overwrites the file, the SQLite table is replaced, and rows are unique per city and hour, so a rerun cannot add duplicates.")
        st.write("")

    with card():
        titled("Outlier analysis (IQR and Z-score) — extremes kept as genuine events")
        html_table(pd.DataFrame(tr["outliers"]))
        st.write("")


def page_eda() -> None:
    page_header("Exploratory data analysis", "Each question is answered with a statistic or plot and a finding computed from the data.",
                [("Records", f"{len(df):,}", True), ("Cities", str(df["city"].nunique()), False),
                 ("Period", f"{df['timestamp'].min():%d %b} – {df['timestamp'].max():%d %b}", False)])
    c = st.columns(4)
    kpi(c[0], "Records", f"{len(df):,}", accent=True)
    kpi(c[1], "Features", df.shape[1])
    kpi(c[2], "Cities", df["city"].nunique())
    kpi(c[3], "Period", f"{df['timestamp'].min():%d %b} – {df['timestamp'].max():%d %b}")
    st.write("")

    section("Five questions", "Each one has a chart and a finding written from the numbers.")
    for i, q in enumerate(an.key_questions(df), 1):
        with card():
            titled(f"Question {i}: {q.question}")
            if q.kind == "line":
                show(line_fig(q.data, q.ylabel), 280)
            else:
                show(bar_fig(q.data, q.ylabel, horizontal=(q.kind == "bar_h")), 280)
            callout(f"<b>Finding.</b> {q.finding}")
            with st.expander("The pandas behind this"):
                st.code(q.pandas_code, language="python")
        st.write("")

    section("Distribution and statistics")
    a, b = st.columns(2)
    with a, card():
        titled(f"Distribution of {label(var)}")
        h = an.histogram(df[var])
        fig = px.bar(x=h["centers"], y=h["counts"], labels={"y": "hours"})
        fig.update_traces(marker_color=P["accent"])
        show(fig, 300)
        skew = "mean above median: right-skewed, a tail of severe episodes" if h["mean"] > h["median"] else "mean at or below median"
        st.caption(f"Mean {h['mean']:.1f} · median {h['median']:.1f} ({skew}).")
    with b, card():
        titled(f"Box-plot statistics for {label(var)}")
        box = an.boxplot_stats(df[var])
        html_table(pd.DataFrame({"Statistic": [k.replace("_", " ").capitalize() for k in box], "Value": [round(x, 2) for x in box.values()]}))
        st.write("")
    with card():
        titled("Descriptive statistics")
        html_table(an.descriptive_statistics(df))
        st.write("")

    with card():
        titled("Correlation matrix")
        corr = an.correlation_matrix(df)
        fig = px.imshow(corr.rename(index=label, columns=label), text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                        color_continuous_scale=["#B5495B", P["card"], P["accent"]])
        fig.update_xaxes(tickangle=-40, side="bottom")
        show(fig, 620)
        for t in an.correlation_insights(corr):
            st.markdown(f"- {t}")
        st.write("")

    with card():
        titled("Ask your own question", "Group any column and see the pandas line that produces the answer.")
        c = st.columns(4)
        grp = c[0].selectbox("Group by", ["city", "hour", "day_of_week", "is_weekend", "season", "aqi_category"])
        what = c[1].selectbox("Measure", an.available(df), format_func=label)
        agg = c[2].selectbox("Statistic", ["mean", "max", "min", "median", "count"])
        city = c[3].selectbox("City", ["All cities"] + sorted(df["city"].unique()))
        res, code = an.custom_query(df, grp, what, agg, city)
        show(bar_fig(res.round(2), f"{agg} of {label(what)}"), 300)
        st.code(code, language="python")

    with card():
        titled("Missing values in the current selection")
        html_table(an.missing_summary(df))
        st.write("")


def page_air() -> None:
    page_header("Air quality", "Pollutant levels by city, category and time of day.")
    with card():
        titled("Pollutants by city", "Each pollutant as a percentage of its highest city average, so different units can share one chart.")
        cols = [c for c in an.available(df, list(config.POLLUTANTS)) if c != "aqi"]
        means = df.groupby("city")[cols].mean()
        pct = (means / means.max() * 100).round(1)
        pct.columns = [label(c) for c in pct.columns]
        long = pct.reset_index().melt(id_vars="city", var_name="pollutant", value_name="% of highest city mean")
        show(px.bar(long, x="city", y="% of highest city mean", color="pollutant", barmode="group"), 400)
    with card():
        titled("AQI category mix by city", "Share of hours in each category.")
        mix = pd.crosstab(df["city"], df["aqi_category"], normalize="index").reindex(columns=config.AQI_CATEGORIES, fill_value=0) * 100
        long = mix.reset_index().melt(id_vars="city", var_name="category", value_name="% of hours")
        show(px.bar(long, x="city", y="% of hours", color="category", color_discrete_map=CAT_COLORS,
                    category_orders={"category": config.AQI_CATEGORIES}), 380)
    a, b = st.columns(2)
    with a, card():
        titled(f"{label(var)} — by hour of day")
        show(line_fig(temporal(df, var, "hour"), label(var)), 300)
    with b, card():
        titled(f"{label(var)} — by weekday")
        show(bar_fig(temporal(df, var, "dow"), label(var)), 300)
    with card():
        titled(f"{label(var)} — daily average")
        show(line_fig(temporal(df, var, "date"), label(var)), 320)


def page_weather() -> None:
    page_header("Weather", "Temperature, humidity, wind and pressure, and how they relate to air quality.")
    wvar = st.selectbox("Weather variable", an.available(df, list(config.WEATHER)), format_func=label)
    with card():
        titled(f"{label(wvar)} — daily average")
        show(line_fig(temporal(df, wvar, "date"), label(wvar)), 340)
    a, b = st.columns(2)
    with a, card():
        titled(f"{label(wvar)} — by city")
        show(bar_fig(df.groupby("city")[wvar].mean().sort_values(), label(wvar), horizontal=True), 320)
    with b, card():
        titled(f"{label(wvar)} — by hour of day")
        show(line_fig(temporal(df, wvar, "hour"), label(wvar)), 320)
    with card():
        titled(f"AQI against {label(wvar)}", "Random sample of up to 800 hourly records.")
        sample = df.sample(min(800, len(df)), random_state=1)
        show(px.scatter(sample, x=wvar, y="aqi", color="city", opacity=.7, labels={wvar: label(wvar), "aqi": "AQI"}), 420)


def page_cities() -> None:
    page_header("Cities", "Ranking and comparison. The ranking uses all cities in the chosen date range.")
    with card():
        titled("City ranking by mean AQI")
        html_table(an.city_ranking(df_dates).rename(columns=label))
        st.write("")
    a, b = st.columns(2)
    with a, card():
        titled(f"{label(var)} by city")
        show(bar_fig(df_dates.groupby("city")[var].mean().sort_values(), label(var), horizontal=True), 340)
    with b, card():
        titled("Mean temperature by city")
        show(bar_fig(df_dates.groupby("city")["temperature"].mean().sort_values(), "°C", horizontal=True, color="#C9772E"), 340)
    with card():
        titled(f"{label(var)} — city by hour of day", "Darker cells mean higher values.")
        heat = df_dates.pivot_table(index="city", columns="hour", values=var, aggfunc="mean")
        fig = px.imshow(heat, aspect="auto", labels={"x": "Hour", "y": "", "color": label(var)},
                        color_continuous_scale=heat_ramp())
        show(fig, 360)
    with card():
        titled(f"Weekly {label(var)} by city")
        wk = df.assign(week_start=df["date"].dt.to_period("W-SUN").dt.start_time).groupby(["week_start", "city"])[var].mean().reset_index()
        show(px.line(wk, x="week_start", y=var, color="city", labels={var: label(var)}), 380)


def page_data() -> None:
    page_header("Cleaned dataset", "The CSV written by the ETL, filtered by the sidebar selections.")
    a, b, c = st.columns([3, 3, 1])
    search = a.text_input("Search", placeholder="City, season, category, weekday or date…").strip().lower()
    cols = b.multiselect("Columns", list(DF.columns), default=list(DF.columns))
    n = c.number_input("Rows", min_value=10, max_value=2000, value=200, step=50)
    view = df
    if search:
        mask = pd.Series(False, index=view.index)
        for col in ["city", "season", "aqi_category", "month_name", "day_of_week"]:
            mask |= view[col].astype(str).str.lower().str.contains(search, regex=False)
        mask |= view["timestamp"].dt.strftime("%Y-%m-%d %H:%M").str.contains(search, regex=False)
        view = view[mask]
    view = view[cols] if cols else view
    st.caption(f"{len(view):,} matching rows · showing the first {min(int(n), len(view)):,}")
    html_table(view, int(n))
    st.write("")
    st.download_button("Download filtered data (CSV)", view.to_csv(index=False).encode("utf-8"),
                       file_name="air_quality_filtered.csv", mime="text/csv")


def page_about() -> None:
    page_header("About", "What this project does and where the data comes from.", [])
    st.markdown(f"""
**Project.** *Pakistan Air Quality and Weather*. Phase 01: an ETL pipeline and a structured exploratory analysis.
Phase 02: a scikit-learn Pipeline that forecasts PM2.5 24 hours ahead, with cross-validated hyper-parameter search and a held-out test set.
Phase 03: the same forecast with a PyTorch network, Optuna hyper-parameter tuning and MLflow experiment tracking.

**Extract.** Hourly pollutants from the OpenWeather Air Pollution API (free key, read from `.env` with pydantic-settings)
and hourly weather from Open-Meteo (no key). Without a key the pipeline uses Open-Meteo's keyless air-quality API instead.

**Transform.** Duplicates removed, types fixed, gaps filled per city (interpolation, then median), every row checked by
a Pydantic model, calendar features added, outliers analysed but kept.

**Load.** `data/processed/cleaned_dataset.csv` (written with `index=False`, overwritten on each run) and a SQLite table.

**AQI.** The API gives concentrations, not an index, so a numeric AQI is derived from PM2.5 using the US EPA breakpoints.
It reflects PM2.5 only.

**Machine learning (Phase 02).** Features from the cleaned CSV (PM2.5 lags, rolling mean, hour, city) → `Pipeline(ColumnTransformer → model)` →
`GridSearchCV` with `TimeSeriesSplit` over Ridge, RandomForest and HistGradientBoosting → one evaluation on the last 20 % of the time line.

**Deep learning (Phase 03).** The Phase-02 features → chronological train / validation / test splits (same test hours as Phase 02) →
`Dataset` and `DataLoader` → `AirQualityNet(nn.Module)` (standardise, sin/cos, city embedding, Linear-BatchNorm-ReLU-Dropout blocks) → an explicit training loop with
Huber loss and AdamW → Optuna tuning (7 hyper-parameters, pruning) → final model scored once on the test set. Every run, parameter, metric, plot and the model are tracked in MLflow.

**Limits.** Air-quality values are CAMS model estimates on a coarse grid, not ground-station readings.
The data covers only the recent past, so seasonal conclusions are limited.

**Stack.** Python · pandas · NumPy · Pydantic · pydantic-settings · requests · SQLite · scikit-learn · joblib · PyTorch · Optuna · MLflow · Streamlit · Plotly
""")
    st.caption("Data: OpenWeather (air pollution, ODbL) and Open-Meteo.com (weather, CC BY 4.0).")


# =============================================================================== Phase 02: machine learning
ML_STEPS = [
    ("1 · Features", "Reload the Phase-01 cleaned CSV and add PM2.5 lags (1, 3, 6, 12, 24 h), a 24-hour mean and the target: "
                     "PM2.5 of the same city 24 hours later (`ml/features.py`)."),
    ("2 · Split", "Chronological hold-out: the last 20 % of the time line is the test set. A 24-hour gap is removed "
                  "between train and test so no training target falls inside the test period (`ml/train.py`)."),
    ("3 · Pipeline", "`Pipeline(preprocess → model)`: imputer + scaler for numbers, sin/cos for hour and wind direction, "
                     "one-hot for city, then the model (`ml/pipeline.py`)."),
    ("4 · Search", "`GridSearchCV` with `TimeSeriesSplit` compares Ridge, RandomForest and HistGradientBoosting; "
                   "the lowest mean cross-validated MAE wins."),
    ("5 · Test", "The winner is scored once on the held-out test set, next to a training-mean baseline and a "
                 "persistence baseline (`ml/evaluate.py`)."),
    ("6 · Save", "The whole fitted pipeline is saved with joblib and used by the Forecast page (`ml/predict.py`)."),
]
PIPELINE_DIAGRAM = """Pipeline
 ├─ preprocess : ColumnTransformer
 │    ├─ num  (pollutants, weather, lags, weekend flag)  SimpleImputer(median) → StandardScaler
 │    ├─ cyc  (hour, wind_direction)                     CyclicalEncoder → sin / cos
 │    └─ cat  (city)                                     SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')
 └─ model      : Ridge  |  RandomForestRegressor  |  HistGradientBoostingRegressor   ← chosen by GridSearchCV"""


def ml_ready() -> bool:
    return config.ML_REPORT_PATH.exists() and config.MODEL_PATH.exists() and config.CV_RESULTS_PATH.exists()


def ml_chips() -> list[tuple[str, str, bool]]:
    """Banner chips for the ML pages: what is predicted and, once trained, how well."""
    if not ml_ready():
        return [("Target", f"PM2.5 +{config.HORIZON_HOURS} h", True), ("Models compared", "3", False), ("Status", "not trained yet", False)]
    R = get_ml_report()
    return [("Target", f"PM2.5 +{config.HORIZON_HOURS} h", True), ("Best model", R["search"]["best_model"].replace("Regressor", ""), False),
            ("Test MAE", f"{R['test']['mae']:.2f} µg/m³", False), ("Trained", f"{pd.Timestamp(R['generated_at']):%d %b, %H:%M}", False)]


def ml_stepper(R: dict) -> None:
    """Four ML steps with the numbers of the last training run (same look as the ETL stepper)."""
    d, S, T, f = R["data"], R["search"], R["test"], R["features"]
    steps = [
        ("Features", f"{d['rows_ml_table']:,}", f"rows with a target · {f['n_input_columns']} inputs"),
        ("Split", f"{d['rows_train']:,}", f"train rows · {d['rows_test']:,} test · {d['gap_hours']} h gap"),
        ("Search", f"{S['n_fits']}", f"fits · {S['type']} + TimeSeriesSplit"),
        ("Test", f"{T['mae']:.2f}", f"MAE µg/m³ · R² {T['r2']:.2f}"),
    ]
    html = "".join(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div><div class="m">{m}</div>'
                   f'<div class="s">{s}</div></div>' for i, (t, m, s) in enumerate(steps, 1))
    st.markdown(f'<div class="stepper">{html}</div>', unsafe_allow_html=True)


@st.cache_data
def load_ml_report(_mtime: float) -> dict:
    return json.loads(config.ML_REPORT_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_cv_results(_mtime: float) -> pd.DataFrame:
    return pd.read_csv(config.CV_RESULTS_PATH)


@st.cache_data
def load_test_predictions(_mtime: float) -> pd.DataFrame:
    return pd.read_csv(config.TEST_PREDICTIONS_PATH, parse_dates=["timestamp"])


@st.cache_resource
def load_ml_model(_mtime: float):
    return ml_predict.load_model()


def get_ml_report() -> dict:
    return load_ml_report(config.ML_REPORT_PATH.stat().st_mtime)


def train_panel(expanded: bool = False) -> None:
    """Run Phase 02 from the browser (same code as `python ml/train.py`)."""
    with st.expander("Train / retrain the model", expanded=expanded):
        a, b, c = st.columns(3)
        grid_size = a.radio("Search size", ["Fast (4 candidates)", "Full (16 candidates)"], key="ml_grid")
        search = b.radio("Search type", ["GridSearchCV", "RandomizedSearchCV"], key="ml_search")
        n_iter = c.number_input("Random candidates", 2, 16, 8, key="ml_iter", disabled=search == "GridSearchCV")
        st.caption("The fast grid takes seconds. The full grid fits 16 candidates × 5 folds = 80 pipelines "
                   "and can take a few minutes. Same as `python ml/train.py [--fast] [--search random]`.")
        if st.button("Train now", key="ml_train_btn"):
            with st.spinner("Training: cross-validated search, then one evaluation on the held-out test set…"):
                try:
                    ml_train.run(search="grid" if search == "GridSearchCV" else "random", n_iter=int(n_iter),
                                 fast=grid_size.startswith("Fast"))
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
                    return
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()


def need_model() -> None:
    empty_state("No trained model yet", "Train one below, or run python ml/train.py in a terminal and reload this page. "
                "The fast search takes seconds.", "🤖")
    st.write("")
    train_panel(expanded=True)
    st.stop()


def page_ml_pipeline() -> None:
    page_header("ML pipeline", "Phase 02: a scikit-learn Pipeline, cross-validated hyper-parameter search and a held-out test set.", ml_chips())
    if ml_ready():
        ml_stepper(get_ml_report())
    callout(f"<b>Task.</b> Predict PM2.5 <b>{config.HORIZON_HOURS} hours ahead</b> for a city (regression) from the current "
            "pollutants and weather, recent PM2.5 history and the hour of day. Data: the cleaned CSV produced by Phase 01.")
    ml_table = ml_features.build_ml_dataset(DF)
    if ml_ready():
        d = get_ml_report()["data"]
        c = st.columns(4)
        kpi(c[0], "Cleaned rows (Phase 01)", f"{d['rows_in_cleaned_csv']:,}", f"{len(d['cities'])} cities", accent=True)
        kpi(c[1], "Rows with a target", f"{d['rows_ml_table']:,}", f"{d['rows_without_target_dropped']:,} dropped: no future value")
        kpi(c[2], "Training rows", f"{d['rows_train']:,}", f"{d['train_start'][:10]} → {d['train_end'][:10]}")
        kpi(c[3], "Test rows (held out)", f"{d['rows_test']:,}", f"{d['test_start'][:10]} → {d['test_end'][:10]}")
    else:
        c = st.columns(2)
        kpi(c[0], "Cleaned rows (Phase 01)", f"{len(DF):,}", f"{DF['city'].nunique()} cities", accent=True)
        kpi(c[1], "Rows with a target", f"{len(ml_table):,}", "not trained yet")
    st.write("")

    if ml_ready():
        R0 = get_ml_report()
        tb = R0["data"]["target_balance"]
        a, b = st.columns([3, 2])
        with a, card():
            titled("Target and class balance", "Regression: the target is a continuous number (PM2.5, µg/m³), so there are no classes. "
                                               "Its balance is the share of hours in each AQI category.")
            html_table(pd.DataFrame({"AQI category": list(tb["all"]["category_share_pct"]),
                                     "all rows %": list(tb["all"]["category_share_pct"].values()),
                                     "train %": list(tb["train"]["category_share_pct"].values()),
                                     "test %": list(tb["test"]["category_share_pct"].values())}))
            st.caption(f"Target (all rows): mean {tb['all']['mean']}, median {tb['all']['median']}, std {tb['all']['std']}, "
                       f"90th percentile {tb['all']['p90']}, max {tb['all']['max']} µg/m³.")
            st.write("")
        with b, card():
            titled("Baseline scores", "Test MAE (lower is better). A model must beat these.")
            html_table(pd.DataFrame([{"baseline": k, "MAE": v["mae"], "R²": v["r2"]} for k, v in R0["baselines"].items()]))
            st.caption("Split: chronological, done before any fitting. It is deterministic, so it needs no random_state and "
                       "no stratify (those are for random splits of class labels).")
            st.write("")

    with card():
        titled("Steps", "Each step is one file in the ml/ package.")
        html_table(pd.DataFrame(ML_STEPS, columns=["step", "what happens"]))
        st.write("")
    with card():
        titled("The Pipeline object", "Preprocessing lives inside the Pipeline, so cross-validation re-fits it on each training fold only.")
        st.code(PIPELINE_DIAGRAM, language="text")
    a, b = st.columns(2)
    groups = ml_features.feature_columns(ml_table)
    with a, card():
        titled("Model inputs", "Raw columns that go into the pipeline.")
        html_table(pd.DataFrame([{"group": k, "columns": ", ".join(v)} for k, v in groups.items()]))
        st.caption("Not used: `aqi` (computed from PM2.5, it would just repeat the answer) and calendar columns such as month.")
        st.write("")
    with b, card():
        titled("Hyper-parameter search space")
        grid = ml_pipeline.describe_grid(ml_pipeline.param_grid())
        html_table(pd.DataFrame([{"model": g["model"], "searched": "; ".join(f"{k}: {v}" for k, v in g["hyper_parameters"].items()),
                                  "candidates": g["candidates"]} for g in grid]))
        st.caption(f"{ml_pipeline.count_candidates(ml_pipeline.param_grid())} candidates × {config.CV_SPLITS} folds "
                   f"= {ml_pipeline.count_candidates(ml_pipeline.param_grid()) * config.CV_SPLITS} fits, plus 1 final refit on all training rows. "
                   "model__alpha means: the pipeline step named model, parameter alpha.")
        st.write("")
    if ml_ready():
        with card():
            titled("Cross-validation folds (TimeSeriesSplit)", "Every fold trains on the past and validates on the next block of time.")
            html_table(pd.DataFrame(get_ml_report()["search"]["cv"]["folds"]))
            st.write("")
        R1 = get_ml_report()
        with card():
            titled("Reproducibility and the saved model", f"Seed random_state = {R1['seed']['random_state']}. "
                                                        f"Trained with scikit-learn {R1['versions']['scikit-learn']}, pandas {R1['versions']['pandas']}, "
                                                        f"numpy {R1['versions']['numpy']} (requirements-lock.txt pins them).")
            st.code("import joblib\nimport pandas as pd\n\nmodel = joblib.load('models/best_model.joblib')   # the whole Pipeline: preprocessing + model\n"
                    "new_row = pd.DataFrame([{...raw, un-scaled columns...}])\nmodel.predict(new_row)                          # PM2.5 in 24 hours\n",
                    language="python")
            st.caption(f"Seed used by: {R1['seed']['used_by']} A .joblib file is only guaranteed to load with the scikit-learn version that saved it.")
            st.write("")
    section("Train or retrain", "Same code as python ml/train.py.")
    train_panel(expanded=not ml_ready())


def page_ml_results() -> None:
    if not ml_ready():
        page_header("Model results", "Cross-validation scores, the held-out test score and diagnostics.", ml_chips())
        need_model()
    R = get_ml_report()
    page_header("Model results", "Cross-validation scores, the held-out test score and diagnostics.", ml_chips())
    S, T = R["search"], R["test"]
    cv_df = load_cv_results(config.CV_RESULTS_PATH.stat().st_mtime)
    preds = load_test_predictions(config.TEST_PREDICTIONS_PATH.stat().st_mtime)
    persist = R["baselines"]["Persistence (PM2.5 now)"]

    c = st.columns(4)
    kpi(c[0], "Best model", S["best_model"].replace("Regressor", ""), S["best_params"] or "default settings", accent=True)
    kpi(c[1], "Best CV MAE", f"{S['best_cv_mae']:.2f}", f"± {S['best_cv_mae_std']:.2f} µg/m³ over {S['cv']['n_splits']} folds")
    kpi(c[2], "Test MAE", f"{T['mae']:.2f}", f"R² {T['r2']:.3f} · RMSE {T['rmse']:.2f}")
    kpi(c[3], "vs persistence", f"{R['improvement_vs_persistence_pct']:+.1f}%", f"persistence MAE {persist['mae']:.2f}")
    st.write("")
    gap = T["mae"] - S["best_cv_mae"]
    finding(f"The model was chosen on <b>cross-validation</b> (CV MAE {S['best_cv_mae']:.2f}) and then scored <b>once</b> on "
            f"{T['rows']:,} unseen later hours (test MAE {T['mae']:.2f}, a difference of {gap:+.2f} µg/m³). "
            f"Train MAE during CV was {S['best_train_mae']:.2f}: "
            + ("a large gap to the CV score would signal over-fitting." if S["best_train_mae"] < 0.7 * S["best_cv_mae"]
               else "close to the CV score, so no strong over-fitting."))
    finding(f"In plain words: a 24-hour forecast is off by <b>{T['mae']:.1f} µg/m³</b> on average ({T['mae_pct_of_mean']}% of the mean PM2.5), "
            f"<b>{T['share_within_tol']}%</b> of forecasts land within ±{T['tolerance']:.0f} µg/m³, and the bias is {T['bias']:+.1f} µg/m³ "
            f"({'it under-predicts slightly' if T['bias'] > 0 else 'it over-predicts slightly'}). Residual plot below.")

    a, b = st.columns(2)
    with a, card():
        titled("Test MAE: model vs baselines", "Lower is better. A model must beat 'same as now'.")
        bars = pd.Series({"Training mean": R["baselines"]["Training mean"]["mae"], "Persistence": persist["mae"],
                          f"Best model ({S['best_model'].replace('Regressor', '')})": T["mae"]})
        show(bar_fig(bars, "MAE (µg/m³)"), 300)
    with b, card():
        titled("Best candidate of each model family", "Mean CV MAE, from the search.")
        html_table(pd.DataFrame(S["per_model"])[["model", "params", "mean_cv_mae", "std_cv_mae", "mean_cv_r2"]])
        st.write("")

    with card():
        titled("All candidates, best first", f"{S['type']}: {S['n_candidates']} candidates × {S['cv']['n_splits']} folds = {S['n_fits']} fits.")
        html_table(cv_df[["rank", "model", "params", "mean_cv_mae", "std_cv_mae", "mean_cv_rmse", "mean_cv_r2", "mean_train_mae"]], 20)
        st.write("")

    a, b = st.columns(2)
    with a, card():
        titled("Actual vs predicted (test set)", "x = actual PM2.5, y = predicted (µg/m³). Points on the dashed diagonal are perfect forecasts.")
        sample = preds.sample(min(len(preds), 2500), random_state=0)
        fig = px.scatter(sample, x="y_true", y="y_pred", opacity=.45, labels={"y_true": "Actual PM2.5", "y_pred": "Predicted PM2.5"})
        fig.update_traces(marker=dict(color=P["accent"], size=5))
        top = float(max(sample["y_true"].max(), sample["y_pred"].max()))
        fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=P["muted"], dash="dash"), showlegend=False))
        show(fig, 340)
    with b, card():
        titled("Residuals (actual − predicted)", "In µg/m³. Centred near 0 means no systematic bias.")
        fig = px.histogram(preds, x="residual", nbins=40, labels={"residual": "Residual (µg/m³)"})
        fig.update_traces(marker_color=P["accent"])
        show(fig, 340)

    with card():
        city = st.selectbox("City", sorted(preds["city"].unique()), key="ml_city")
        titled(f"{city}: actual and predicted PM2.5 during the test period", "Each point is the value 24 hours after the plotted hour was known.")
        g = preds[preds["city"] == city].sort_values("timestamp")
        long = g.melt(id_vars="timestamp", value_vars=["y_true", "y_pred"], var_name="series", value_name="PM2.5")
        long["series"] = long["series"].map({"y_true": "Actual", "y_pred": "Predicted"})
        show(px.line(long, x="timestamp", y="PM2.5", color="series"), 320)

    a, b = st.columns(2)
    with a, card():
        titled("Permutation importance", "How much test MAE gets worse when one input is shuffled.")
        imp = pd.DataFrame(R["importance"]).head(12).set_index("feature")["mae_increase"].sort_values()
        show(bar_fig(imp, "MAE increase (µg/m³)", horizontal=True), 360)
    with b, card():
        titled("Test MAE by city")
        pc = pd.DataFrame(R["per_city"]).set_index("city")["mae"].sort_values()
        show(bar_fig(pc, "MAE (µg/m³)", horizontal=True), 360)
    st.caption(f"scikit-learn {R['versions']['scikit-learn']} · trained {R['generated_at']} · {R['total_seconds']} s")


def page_forecast() -> None:
    page_header("Forecast", f"PM2.5 {config.HORIZON_HOURS} hours after the latest reading, from the saved pipeline.", ml_chips())
    if not ml_ready():
        need_model()
    model = load_ml_model(config.MODEL_PATH.stat().st_mtime)
    fc = ml_predict.forecast_latest(model, DF)
    c = st.columns(3)
    worst = fc.iloc[0]
    kpi(c[0], "Highest forecast", worst["city"], f"{worst['pm2_5_forecast']:.1f} µg/m³ · {worst['forecast_category']}", accent=True)
    kpi(c[1], "Lowest forecast", fc.iloc[-1]["city"], f"{fc.iloc[-1]['pm2_5_forecast']:.1f} µg/m³ · {fc.iloc[-1]['forecast_category']}")
    kpi(c[2], "Forecast time", f"{fc['forecast_for'].iloc[0]:%d %b %H:%M}", f"from data up to {fc['as_of'].iloc[0]:%d %b %H:%M}")
    st.write("")
    a, b = st.columns([3, 2])
    with a, card():
        ann_forecast_table()
    with b, card():
        titled("Forecast table (scikit-learn)")
        html_table(fc[["city", "pm2_5_now", "pm2_5_forecast", "forecast_aqi", "forecast_category"]])
        st.download_button("Download forecast (CSV)", fc.to_csv(index=False).encode("utf-8"),
                           "pm25_forecast.csv", "text/csv")
        st.write("")

    with card():
        titled("What if…?", "Change today's weather for one city and watch the forecast react. "
                            "The PM2.5 history (lags) stays as observed.")
        latest = ml_predict.latest_rows(DF).set_index("city")
        city = st.selectbox("City", list(latest.index), key="wi_city")
        row = latest.loc[city].copy()
        row["city"] = city
        a, b, c3 = st.columns(3)
        temp = a.slider("Temperature (°C)", -5.0, 45.0, float(round(row["temperature"], 1)), 0.5, key=f"wi_t_{city}")
        hum = b.slider("Humidity (%)", 5.0, 100.0, float(round(row["humidity"], 0)), 1.0, key=f"wi_h_{city}")
        wind = c3.slider("Wind speed (km/h)", 0.0, 60.0, float(round(row["wind_speed"], 1)), 0.5, key=f"wi_w_{city}")
        base = ml_predict.what_if(model, row, {})
        new = ml_predict.what_if(model, row, {"temperature": temp, "humidity": hum, "wind_speed": wind})
        cat = lambda v: etl_pipeline.aqi_to_category(etl_pipeline.pm25_to_aqi(pd.Series([max(v, 0.0)]))).iloc[0]  # noqa: E731
        k = st.columns(3)
        kpi(k[0], "Forecast, as observed", f"{base:.1f}", f"µg/m³ · {cat(base)}")
        kpi(k[1], "Forecast, with your inputs", f"{new:.1f}", f"µg/m³ · {cat(new)}")
        kpi(k[2], "Change", f"{new - base:+.1f}", "µg/m³")
        st.write("")
    st.caption("Educational model trained on a short, modelled data set (CAMS air-quality estimates); not an official forecast.")




# =============================================================================== Phase 03: PyTorch + MLflow
DL_INSTALL = "pip install -r requirements-dl.txt"
DL_STEPS = [
    ("1 · Data", "Reload the Phase-01 cleaned CSV, build the Phase-02 features and split the time line: train, validation, test. "
                 "The test set is the same hours as in Phase 02 (`dl/data.py`)."),
    ("2 · Dataset and DataLoader", "`AirQualityDataset` returns one row; `DataLoader` stacks rows into batches and shuffles only the training data."),
    ("3 · Model", "`AirQualityNet(nn.Module)`: standardise, sin/cos for angles, a city embedding, then Linear → BatchNorm → ReLU → Dropout blocks. It predicts the 24-hour CHANGE from PM2.5 now (`dl/model.py`)."),
    ("4 · Training loop", "zero_grad, forward, loss, backward, step for every batch; `model.eval()` and `torch.no_grad()` for validation (`dl/train.py`)."),
    ("5 · Tuning", "Optuna searches 7 hyper-parameters; each trial is a nested MLflow run; score = validation MAE (`dl/tune.py`)."),
    ("6 · Track and test", "The best settings are retrained with early stopping, scored once on the test set and logged to MLflow with the model (`dl/run.py`)."),
]
TRAIN_LOOP_CODE = '''for x_num, x_cyc, city, y in loader:
    optimizer.zero_grad()                              # 1. clear the old gradients (PyTorch adds new ones to them)
    pred = model(x_num, x_cyc, city)                   # 2. forward pass
    loss = loss_fn(pred, model.standardize_target(y, x_num))  # 3. loss: how wrong was this batch?
    loss.backward()                                    # 4. backward pass: d(loss)/d(weight) for every weight
    optimizer.step()                                   # 5. update every weight a little (AdamW)

@torch.no_grad()                                       # validation: no graph, no gradients
def evaluate(model, loader, loss_fn):
    model.eval()                                       # Dropout off, BatchNorm uses its running statistics
    for x_num, x_cyc, city, y in loader:
        out = model(x_num, x_cyc, city)                # forward only: no backward(), no step()
    ...                                                # (model.train() is switched back on at the next epoch)'''
DATASET_CODE = '''class AirQualityDataset(Dataset):
    def __len__(self):  return len(self.y)             # how many rows
    def __getitem__(self, i):                          # ONE row
        return self.x_num[i], self.x_cyc[i], self.city[i], self.y[i]

loaders = {"train": DataLoader(train_ds, batch_size=B, shuffle=True, drop_last=True),
           "val":   DataLoader(val_ds,   batch_size=1024, shuffle=False),
           "test":  DataLoader(test_ds,  batch_size=1024, shuffle=False)}
x_num, x_cyc, city, y = next(iter(loaders["train"]))   # shapes: (B, n_numeric) (B, 2) (B,) (B,)'''
MODEL_DIAGRAM = """x_num (B, n_numeric) ─► Standardize ───────────────┐
x_cyc (B, 2)         ─► CyclicEncode (sin, cos) ───┼─► Concat ─► [Linear ─► BatchNorm1d ─► ReLU ─► Dropout] × n_layers ─► Linear(→1) ─► (B,)
city  (B,)           ─► Embedding ─────────────────┘                                      standardised 24 h CHANGE ─► × std + mean + PM2.5 now ─► µg/m³"""


@st.cache_resource(show_spinner="Loading PyTorch, MLflow and Optuna…")
def dl_libs():
    """The Phase-03 libraries are optional: Phases 01 and 02 keep working without them."""
    try:
        from dl import predict as p
        from dl import run as r
        from dl import tracking as t
        return {"predict": p, "run": r, "tracking": t}, None
    except Exception as exc:      # ImportError, or a DLL / wheel problem
        return None, f"{type(exc).__name__}: {exc}"


def dl_ready() -> bool:
    return config.DL_REPORT_PATH.exists() and config.DL_TRIALS_PATH.exists() and config.DL_TEST_PREDICTIONS_PATH.exists()


@st.cache_data
def load_dl_report(_mtime: float) -> dict:
    return json.loads(config.DL_REPORT_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_dl_trials(_mtime: float) -> pd.DataFrame:
    return pd.read_csv(config.DL_TRIALS_PATH)


@st.cache_data
def load_dl_predictions(_mtime: float) -> pd.DataFrame:
    return pd.read_csv(config.DL_TEST_PREDICTIONS_PATH, parse_dates=["timestamp"])


def get_dl_report() -> dict:
    return load_dl_report(config.DL_REPORT_PATH.stat().st_mtime)


def dl_chips() -> list[tuple[str, str, bool]]:
    if not dl_ready():
        return [("Target", f"PM2.5 +{config.HORIZON_HOURS} h", True), ("Model", "PyTorch network", False), ("Status", "not trained yet", False)]
    R = get_dl_report()
    return [("Target", f"PM2.5 +{config.HORIZON_HOURS} h", True), ("Test MAE", f"{R['final']['test']['mae']:.2f} µg/m³", False),
            ("Trials", str(R["tuning"]["n_trials"]), False), ("Trained", f"{pd.Timestamp(R['generated_at']):%d %b, %H:%M}", False)]


def dl_stepper(R: dict) -> None:
    d, m, t, f = R["data"], R["model"], R["tuning"], R["final"]
    steps = [
        ("Data", f"{d['rows_train']:,}", f"train rows · {d['rows_val']:,} validation · {d['rows_test']:,} test"),
        ("Model", f"{m['parameters']['trainable']:,}", f"trainable weights · batch of {m['batch_size_traced']} traced"),
        ("Train", f"{f['history']['best_epoch']}/{f['history']['epochs_run']}", "best epoch / epochs run · early stopping"),
        ("Track", f"{t['n_trials'] + (3 if R['baseline'] else 2)}", f"MLflow runs · {t['n_trials']} Optuna trials ({t['n_pruned']} pruned)"),
    ]
    html = "".join(f'<div class="step"><div class="n">{i}</div><div class="t">{a}</div><div class="m">{b}</div>'
                   f'<div class="s">{c}</div></div>' for i, (a, b, c) in enumerate(steps, 1))
    st.markdown(f'<div class="stepper">{html}</div>', unsafe_allow_html=True)


def dl_libs_missing() -> None:
    libs, err = dl_libs()
    if libs is None:
        callout(f"<b>PyTorch, MLflow and Optuna are not available in this Python.</b> Install them with <code>{DL_INSTALL}</code> "
                f"(see the README, section Phase 03, if pip cannot find torch for your Python version). Reason: {_esc(str(err))[:220]}")


def need_dl() -> None:
    empty_state("No PyTorch model yet", "Train one below, or run python dl/run.py in a terminal and reload this page. "
                "python dl/run.py --fast takes about a minute.", "🧠")
    st.write("")
    dl_train_panel(expanded=True)
    st.stop()


def dl_train_panel(expanded: bool = False) -> None:
    """Run Phase 03 from the browser (same code as `python dl/run.py`)."""
    with st.expander("Train, tune and track now", expanded=expanded):
        libs, _ = dl_libs()
        a, b, c = st.columns(3)
        fast = a.checkbox("Fast demo (4 trials, 15 epochs)", value=True, key="dl_fast")
        trials = b.number_input("Optuna trials", 4, 60, config.DL_N_TRIALS, key="dl_trials", disabled=fast)
        epochs = c.number_input("Max epochs per run", 10, 120, config.DL_MAX_EPOCHS, key="dl_epochs", disabled=fast)
        baseline = st.checkbox("Include the overfitting baseline run", value=True, key="dl_base")
        st.caption("The fast demo takes about a minute. The full run (20 trials, up to 60 epochs) takes a few minutes. "
                   "Same as `python dl/run.py [--fast]`. Every run is tracked in MLflow.")
        if libs is None:
            dl_libs_missing()
            return
        if st.button("Train now", key="dl_train_btn"):
            lines: list[str] = []
            n_tr, n_ep, pat = (4, 15, 4) if fast else (int(trials), int(epochs), config.DL_PATIENCE)
            with st.spinner("Training: baseline, Optuna tuning, final model, MLflow logging…"):
                try:
                    libs["run"].run_all(n_tr, n_ep, pat, skip_baseline=not baseline, log=lines.append)
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
                    return
            st.session_state["dl_log"] = "\n".join(lines)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        if st.session_state.get("dl_log"):
            st.code(st.session_state["dl_log"], language="text")


def curves_fig(h: dict, over: dict) -> go.Figure:
    """Training and validation loss per epoch, the best epoch marked and the overfitting region shaded."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["epoch"], y=h["train_loss"], name="training loss", mode="lines", line=dict(color=P["accent"], width=2.6)))
    fig.add_trace(go.Scatter(x=h["epoch"], y=h["val_loss"], name="validation loss", mode="lines", line=dict(color=BASE_COLORS[0], width=2.6)))
    be = h["best_epoch"]
    fig.add_vline(x=be, line_dash="dash", line_color=P["muted"])
    fig.add_annotation(x=be, y=h["val_loss"][be - 1], text=f"lowest validation loss: epoch {be}", showarrow=True, arrowhead=2,
                       ax=55, ay=-45, font=dict(color=P["text"], size=11))
    if over["overfits"]:
        fig.add_vrect(x0=be, x1=h["epoch"][-1], fillcolor=BASE_COLORS[2], opacity=.10, line_width=0,
                      annotation_text="overfitting", annotation_position="top left", annotation_font=dict(color=P["text"], size=11))
    fig.update_xaxes(title_text="epoch")
    fig.update_yaxes(title_text="loss (standardised 24 h change)")
    return fig


def loss_shapes_fig() -> go.Figure:
    """MSE, MAE and Huber loss against the size of the error (in standard deviations)."""
    import numpy as np
    e = np.linspace(-4, 4, 161)
    d = config.DL_HUBER_DELTA
    huber = np.where(np.abs(e) <= d, 0.5 * e ** 2, d * (np.abs(e) - 0.5 * d))
    fig = go.Figure()
    for name, y, color in [("MSE (error²)", e ** 2, BASE_COLORS[2]), ("MAE (|error|)", np.abs(e), BASE_COLORS[1]), ("Huber (what we use)", huber, P["accent"])]:
        fig.add_trace(go.Scatter(x=e, y=y, name=name, mode="lines", line=dict(color=color, width=3)))
    fig.update_xaxes(title_text="error = prediction − actual (standard deviations)")
    fig.update_yaxes(title_text="loss", range=[0, 8])
    return fig


def page_dl_pipeline() -> None:
    page_header("DL pipeline", "Phase 03: Dataset and DataLoader, an nn.Module, an explicit training loop, Optuna tuning and MLflow tracking.", dl_chips())
    ready = dl_ready()
    R = get_dl_report() if ready else None
    if ready:
        dl_stepper(R)
    callout(f"<b>Task.</b> The same as Phase 02: predict PM2.5 <b>{config.HORIZON_HOURS} hours ahead</b> for a city (regression), now with a PyTorch "
            "network. It is scored on the <b>same held-out test hours</b> as the scikit-learn model, so the two phases can be compared fairly.")
    if ready:
        d = R["data"]
        c = st.columns(4)
        kpi(c[0], "Rows with a target", f"{d['rows_ml_table']:,}", f"{len(d['cities'])} cities", accent=True)
        kpi(c[1], "Training rows", f"{d['rows_train']:,}", f"{d['train_start'][:10]} → {d['train_end'][:10]}")
        kpi(c[2], "Validation rows", f"{d['rows_val']:,}", f"{d['val_start'][:10]} → {d['val_end'][:10]}")
        kpi(c[3], "Test rows (held out)", f"{d['rows_test']:,}", f"{d['test_start'][:10]} → {d['test_end'][:10]}")
        st.write("")
    else:
        n_target_rows = len(ml_features.build_ml_dataset(DF))
        c = st.columns(2)
        kpi(c[0], "Cleaned rows (Phase 01)", f"{len(DF):,}", f"{DF['city'].nunique()} cities", accent=True)
        kpi(c[1], "Rows with a target", f"{n_target_rows:,}", "not trained yet")
        st.write("")

    with card():
        titled("Steps", "Each step is one file in the dl/ package.")
        html_table(pd.DataFrame(DL_STEPS, columns=["step", "what happens"]))
        st.write("")

    section("1 · Data: Dataset, DataLoader and the splits", "How rows become batches of tensors.")
    a, b = st.columns([3, 2])
    with a, card():
        titled("Splits (chronological, never random)", "Neighbouring hours are almost identical; a random split would put them on both sides and flatter the score.")
        if ready:
            d = R["data"]
            html_table(pd.DataFrame([
                {"split": "train", "rows": d["rows_train"], "period": f"{d['train_start'][:16]} → {d['train_end'][:16]}", "used for": "fitting the weights and the standardisation statistics"},
                {"split": "validation", "rows": d["rows_val"], "period": f"{d['val_start'][:16]} → {d['val_end'][:16]}", "used for": "tuning and early stopping"},
                {"split": "test", "rows": d["rows_test"], "period": f"{d['test_start'][:16]} → {d['test_end'][:16]}", "used for": "the final score, once (same hours as Phase 02)"}]))
            miss = d["rows_dropped_missing_input"]
            st.caption(f"A {d['gap_hours']}-hour gap is dropped before validation and before test, because a row's target lies 24 h in its future. "
                       f"Rows with a missing input were dropped: train {miss['train']}, validation {miss['val']}, test {miss['test']} "
                       f"(the first day of each city has no 24-hour lag). Seed {R['seed']}.")
        else:
            st.caption("Train once to see the exact rows and dates.")
        st.write("")
    with b, card():
        titled("Dataset and DataLoader")
        st.code(DATASET_CODE, language="python")
    with card():
        titled("What a Dataset and a DataLoader are", "")
        html_table(pd.DataFrame([
            {"object": "Dataset", "job": "knows how many rows there are and returns ONE row as tensors: (x_num, x_cyc, city, y)"},
            {"object": "DataLoader", "job": "asks the Dataset for B rows and stacks them into a batch; reshuffles the training rows every epoch (seeded)"},
            {"object": "batch", "job": "x_num (B, n_numeric), x_cyc (B, 2), city (B,), y (B,). One optimiser step uses one batch"},
            {"object": "drop_last=True (train)", "job": "BatchNorm cannot learn statistics from a batch of one row, so an incomplete last batch is dropped"}]))
        st.write("")

    section("2 · Model: one batch through the nn.Module", "Output shape after every layer, from a real validation batch.")
    with card():
        titled("Architecture")
        st.code(MODEL_DIAGRAM, language="text")
        st.caption("B = batch size. Standardisation (training mean and std) and the sin/cos encoding are layers inside the model, "
                   "so the logged model takes RAW features and the live prediction needs no separate scaler. The network predicts the 24-hour CHANGE from PM2.5 now; "
                   "the model adds it to the current value, so 'tomorrow = now' is built in and only the correction is learned.")
    if ready:
        m = R["model"]
        a, b = st.columns([3, 2])
        with a, card():
            titled(f"Tensor shapes for one batch of {m['batch_size_traced']} rows", "step = the layer's name in the model; the last column is the shape of its output.")
            html_table(pd.DataFrame([{"step": r["step"], "layer": r["layer"], "output shape": str(tuple(r["shape"])), "dtype": r["dtype"]} for r in m["shape_trace"]]))
            st.caption("`head` gives (B, 1); `.squeeze(-1)` turns it into (B,), one number per row (the standardised change).")
            st.write("")
        with b, card():
            titled("Size of the model")
            kp = m["parameters"]
            html_table(pd.DataFrame([{"item": "trainable weights", "count": f"{kp['trainable']:,}"}, {"item": "buffers (fixed statistics)", "count": f"{kp['buffers']:,}"},
                                     {"item": "layers (hidden)", "count": R["tuning"]["best_params"]["n_layers"]},
                                     {"item": "units per layer", "count": R["tuning"]["best_params"]["hidden_size"]},
                                     {"item": "dropout", "count": R["tuning"]["best_params"]["dropout"]}]))
            st.caption("Values are those of the best model. Trainable weights are what the optimiser changes; buffers are the standardisation "
                       "statistics and BatchNorm running statistics.")
            st.write("")
    else:
        callout("Train the model to see the real tensor shapes of one batch.")

    section("3 · Loss function", "How wrong is a prediction?")
    a, b = st.columns(2)
    with a, card():
        titled("Huber loss on the standardised 24-hour change")
        show(loss_shapes_fig(), 320)
    with b, card():
        titled("Why Huber")
        st.markdown(f"""
- PM2.5 (and its 24-hour change, which the network predicts) is a **continuous** number, so this is **regression** (a classification loss such as cross-entropy does not apply).
- **MSE** squares the error, so a few extreme pollution spikes dominate the gradient.
- **MAE** ignores the size of the error, but its gradient does not shrink near zero, so the end of training is noisy.
- **Huber** is quadratic for small errors (smooth) and linear above δ = {config.DL_HUBER_DELTA:g} standard deviation (robust). Spikes are real data, but one spike should not rule the weights.
- The reported metric is **MAE** in µg/m³, which Huber tracks closely.
""")

    section("4 · Training loop", "The five steps of one batch, and what changes for validation.")
    a, b = st.columns([3, 2])
    with a, card():
        titled("The loop (dl/train.py)")
        st.code(TRAIN_LOOP_CODE, language="python")
    with b, card():
        titled("Why each step")
        html_table(pd.DataFrame([
            {"call": "optimizer.zero_grad()", "why": "gradients ACCUMULATE; without it a step would use the sum of all earlier batches"},
            {"call": "model(...)", "why": "forward pass: batch in, predictions out"},
            {"call": "loss_fn(...)", "why": "one number saying how wrong the batch was"},
            {"call": "loss.backward()", "why": "autograd: gradient of the loss for every weight"},
            {"call": "optimizer.step()", "why": "each weight moves a little against its gradient"},
            {"call": "model.eval()", "why": "Dropout off, BatchNorm uses running statistics: a deterministic answer"},
            {"call": "torch.no_grad()", "why": "no graph is built: less memory, faster, no gradient can leak into the weights"}]))
        st.write("")
    section("Train or retrain", "Same code as python dl/run.py.")
    dl_train_panel(expanded=not ready)


def tidy_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """MLflow's wide table -> a readable one: run, stage, status, main settings and scores."""
    order = {"final": 0, "tuning": 1, "baseline": 2, "trial": 3}
    out = pd.DataFrame({"run": runs["tags.mlflow.runName"], "stage": runs.get("tags.stage"), "status": runs["status"]})
    for col, name in [("params.lr", "lr"), ("params.weight_decay", "weight decay"), ("params.dropout", "dropout"), ("params.n_layers", "layers"),
                      ("params.hidden_size", "units"), ("params.batch_size", "batch"), ("metrics.best_val_mae", "val MAE"),
                      ("metrics.best_epoch", "best epoch"), ("metrics.test_mae", "test MAE")]:
        if col in runs:
            out[name] = pd.to_numeric(runs[col], errors="coerce")
    out["_o"] = out["stage"].map(order).fillna(9)
    out = out.sort_values(["_o", "run"]).drop(columns="_o").reset_index(drop=True)
    return out.round({"lr": 5, "weight decay": 6, "dropout": 2, "val MAE": 2, "test MAE": 2, "best epoch": 0})


def page_dl_tuning() -> None:
    page_header("Tuning & MLflow", "Optuna hyper-parameter search, every run tracked in MLflow, and the logged model loaded back for a live prediction.", dl_chips())
    if not dl_ready():
        need_dl()
    R = get_dl_report()
    T = R["tuning"]
    trials = load_dl_trials(config.DL_TRIALS_PATH.stat().st_mtime)
    done = trials[trials["state"] == "COMPLETE"].copy()
    ml_run = R["mlflow"]

    c = st.columns(4)
    kpi(c[0], "Trials run", f"{T['n_trials']}", f"{T['n_complete']} complete · {T['n_pruned']} pruned", accent=True)
    kpi(c[1], "Best validation MAE", f"{T['best_val_mae']:.2f}", "µg/m³ (the tuning score)")
    kpi(c[2], "Hyper-parameters tuned", f"{len(T['search_space'])}", "see the table below")
    kpi(c[3], "MLflow runs", f"{T['n_trials'] + (3 if R['baseline'] else 2)}", f"experiment {ml_run['experiment']}")
    st.write("")
    finding(f"Optuna ran <b>{T['n_trials']} trials</b> ({T['sampler']}); the pruner stopped {T['n_pruned']} early because they were worse than the median of earlier "
            f"trials. The score of a trial is the <b>validation MAE</b> of its best epoch, so the test set played no part in the choice. "
            f"The best trial reached {T['best_val_mae']:.2f} µg/m³.")

    section("Hyper-parameters tuned", "A hyper-parameter is chosen before training; a weight is learned by training.")
    a, b = st.columns([3, 2])
    with a, card():
        titled("Search space and best values")
        rows = []
        for s in T["search_space"]:
            rng = f"{s['range'][0]:g} … {s['range'][1]:g}" if s["kind"] != "choice" else ", ".join(str(x) for x in s["range"])
            rows.append({"hyper-parameter": s["name"], "type": s["kind"], "range": rng, "best value": f"{T['best_params'][s['name']]:.4g}"
                         if isinstance(T["best_params"][s["name"]], float) else T["best_params"][s["name"]], "meaning": s["meaning"]})
        html_table(pd.DataFrame(rows))
        st.caption(f"Fixed (not tuned): loss = {R['model']['loss']}, optimiser = {R['model']['optimizer']}, up to {T['max_epochs']} epochs, early-stopping patience {T['patience']}, seed {R['seed']}.")
        st.write("")
    with b, card():
        titled("Optimisation history", "Validation MAE of each completed trial, and the best so far.")
        done = done.sort_values("trial")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=done["trial"], y=done["val_mae"], mode="markers", name="trial", marker=dict(color=P["accent"], size=9)))
        fig.add_trace(go.Scatter(x=done["trial"], y=done["val_mae"].cummin(), mode="lines", name="best so far", line=dict(color=BASE_COLORS[0], width=2.6)))
        fig.update_xaxes(title_text="trial")
        fig.update_yaxes(title_text="validation MAE (µg/m³)")
        show(fig, 300)

    a, b = st.columns([3, 2])
    with a, card():
        titled("All trials, best first", f"{T['n_complete']} complete, {T['n_pruned']} pruned.")
        cols = [c for c in ["trial", "state", "val_mae", "lr", "weight_decay", "dropout", "n_layers", "hidden_size", "batch_size", "city_emb_dim", "best_epoch", "epochs_run"] if c in trials]
        html_table(trials[cols].round({"val_mae": 2, "lr": 5, "weight_decay": 6}), 25)
        st.write("")
    with b, card():
        params = [s["name"] for s in T["search_space"]]
        pick = st.selectbox("Score against", params, key="tune_param")
        titled(f"Validation MAE against {pick}")
        fig = px.scatter(done, x=pick, y="val_mae", labels={"val_mae": "validation MAE (µg/m³)"})
        fig.update_traces(marker=dict(color=P["accent"], size=9))
        if pick in ("lr", "weight_decay"):
            fig.update_xaxes(type="log")
        show(fig, 300)

    section("MLflow tracking", "Parameters, metrics, files and the model of every run, browsable in a web UI.")
    a, b = st.columns(2)
    with a, card():
        titled("Where everything is stored")
        html_table(pd.DataFrame([
            {"what": "tracking store (runs, parameters, metrics, tags)", "where": "mlflow.db (SQLite)"},
            {"what": "artifact store (plots, JSON, CSV, logged model)", "where": "mlartifacts/"},
            {"what": "experiment", "where": f"{ml_run['experiment']} (id {ml_run['experiment_id']})"},
            {"what": "final model, load URI", "where": ml_run["load_uri"]},
            {"what": "runs of this training", "where": f"baseline-overfit, tuning (parent of {T['n_trials']} trial runs), final-best"}]))
        st.caption("In the MLflow UI the model appears under the run's Artifacts / Logged models tab; the plots and files under Artifacts.")
        st.write("")
    with b, card():
        titled("Open the MLflow UI")
        st.code(f"{ml_run['ui_command']}        # wait about 30 s, then open {ml_run['ui_url']}", language="bash")
        st.markdown("1. Open the experiment **" + ml_run["experiment"] + "**.\n2. Tick several runs and press **Compare**: parameters, metrics, parallel-coordinates plot.\n"
                    "3. Open **final-best**: Overview (parameters, metrics), **Model metrics** (loss curves per epoch) and **Artifacts**.\n"
                    "4. The nested **trial-NN** runs sit under **tuning**.")
        st.link_button("Open MLflow UI (must be running)", ml_run["ui_url"])

    libs, _ = dl_libs()
    runs = None
    if libs is not None:
        try:
            runs = libs["tracking"].runs_table(R["pipeline_id"])
        except Exception as exc:
            st.warning(f"Could not read MLflow: {exc}")
    with card():
        titled("Runs of the latest training (read from MLflow)", "Compare them like in the UI: same settings, different scores.")
        if runs is not None and not runs.empty:
            html_table(tidy_runs(runs), 40)
            st.caption("val MAE = validation MAE of the best epoch (the tuning score). test MAE is logged only for the final model.")
        else:
            dl_libs_missing()
            if libs is not None:
                st.caption("No runs found in mlflow.db for the latest training.")
        st.write("")
        if libs is not None:
            try:
                arts = libs["tracking"].list_artifacts(ml_run["run_ids"]["final"])
                titled("Artifacts logged for the final run")
                html_table(pd.DataFrame(arts))
                st.caption("The model itself (MLmodel file, weights, code, requirements) is stored as a MLflow logged model next to them.")
            except Exception:
                pass
        st.write("")

    section("Load the logged model and predict live", "What the viva asks for: reload the model FROM MLflow, then predict.")
    with card():
        st.code(f"import mlflow\nmlflow.set_tracking_uri('{ml_run['tracking_uri'].split('/')[-1]}')   # sqlite store\n"
                f"model = mlflow.pytorch.load_model('{ml_run['load_uri']}')\n"
                "model.predict_pm25(x_num, x_cyc, city)      # RAW features in, PM2.5 in µg/m³ out", language="python")
        if libs is None:
            dl_libs_missing()
        elif st.button("Load the model from MLflow and forecast", key="dl_load_btn"):
            st.session_state["dl_loaded"] = True
        if libs is not None and st.session_state.get("dl_loaded"):
            try:
                model = load_logged_dl_model(ml_run["run_ids"]["final"])
                fc = libs["predict"].forecast_latest(model, DF)
            except Exception as exc:
                st.error(f"Could not load the model from MLflow: {exc}")
            else:
                k = st.columns(3)
                kpi(k[0], "Loaded from", "MLflow", ml_run["load_uri"][:34] + "…", accent=True)
                kpi(k[1], "Highest forecast", fc.iloc[0]["city"], f"{fc.iloc[0]['pm2_5_forecast']:.1f} µg/m³ · {fc.iloc[0]['forecast_category']}")
                kpi(k[2], "Forecast time", f"{fc['forecast_for'].iloc[0]:%d %b %H:%M}", f"from data up to {fc['as_of'].iloc[0]:%d %b %H:%M}")
                st.write("")
                table = fc[["city", "pm2_5_now", "pm2_5_forecast", "forecast_category"]].rename(columns={"pm2_5_forecast": "PyTorch forecast"})
                if ml_ready():
                    try:
                        sk = ml_predict.forecast_latest(load_ml_model(config.MODEL_PATH.stat().st_mtime), DF)[["city", "pm2_5_forecast"]]
                        table = table.merge(sk.rename(columns={"pm2_5_forecast": "scikit-learn forecast"}), on="city", how="left")
                    except Exception:
                        pass
                html_table(table)
                st.caption("Forecast for the hour 24 h after each city's latest reading. Educational model; not an official forecast.")
        st.write("")


@st.cache_resource(show_spinner="Loading the model from MLflow…")
def load_logged_dl_model(run_id: str):
    libs, _ = dl_libs()
    return libs["predict"].load_logged_model(run_id)


def ann_forecast_table() -> None:
    """24-hour forecast of the ANN (the PyTorch network), using the model loaded back from MLflow."""
    titled("ANN deep learning forecast, by city", "Artificial neural network (PyTorch), loaded from MLflow. PM2.5 µg/m³.")
    libs, _ = dl_libs()
    if libs is None:
        dl_libs_missing()
        return
    if not dl_ready():
        callout("The ANN is not trained yet. Run <code>python dl/run.py</code> or use the DL pipeline page.")
        return
    try:
        model = load_logged_dl_model(get_dl_report()["mlflow"]["run_ids"]["final"])
        fc = libs["predict"].forecast_latest(model, DF)
    except Exception as exc:
        st.error(f"Could not load the ANN from MLflow: {exc}")
        return
    html_table(fc[["city", "pm2_5_now", "pm2_5_forecast", "forecast_aqi", "forecast_category"]]
               .rename(columns={"pm2_5_forecast": "ANN forecast"}))
    st.write("")


def page_dl_results() -> None:
    page_header("DL results", "The held-out test score, the loss curves, and what was done about overfitting.", dl_chips())
    if not dl_ready():
        need_dl()
    R = get_dl_report()
    F, B, T = R["final"], R["baseline"], R["tuning"]
    preds = load_dl_predictions(config.DL_TEST_PREDICTIONS_PATH.stat().st_mtime)
    test, persist = F["test"], F["baselines"]["Persistence (PM2.5 now)"]
    h, fo = F["history"], F["overfitting"]
    p2 = R.get("phase2")

    c = st.columns(4)
    kpi(c[0], "Test MAE", f"{test['mae']:.2f}", f"µg/m³ · R² {test['r2']:.3f} · RMSE {test['rmse']:.2f}", accent=True)
    kpi(c[1], "Best validation MAE", f"{T['best_val_mae']:.2f}", f"tuning score, {T['n_complete']} trials")
    kpi(c[2], "vs persistence", f"{F['improvement_vs_persistence_pct']:+.1f}%", f"persistence MAE {persist['mae']:.2f}")
    if p2:
        kpi(c[3], "vs scikit-learn (Phase 02)", f"{100 * (p2['test_mae'] - test['mae']) / p2['test_mae']:+.1f}%", f"{p2['model'].replace('Regressor', '')} MAE {p2['test_mae']:.2f}")
    else:
        kpi(c[3], "Best epoch", f"{h['best_epoch']}", f"of {h['epochs_run']} epochs run")
    st.write("")
    gap = test["mae"] - T["best_val_mae"]
    finding(f"The settings were chosen on the <b>validation</b> set (MAE {T['best_val_mae']:.2f}); the model was then scored <b>once</b> on {test['rows']:,} unseen later hours: "
            f"<b>test MAE {test['mae']:.2f} µg/m³</b> (difference {gap:+.2f}). In plain words, a 24-hour forecast is off by {test['mae']:.1f} µg/m³ on average "
            f"({test['mae_pct_of_mean']}% of the mean PM2.5) and {test['share_within_tol']}% of forecasts land within ±{test['tolerance']:.0f} µg/m³.")
    verdict = "beats" if F["improvement_vs_persistence_pct"] > 0 else "does not beat"
    finding(f"Against the benchmark 'tomorrow = now' (persistence, MAE {persist['mae']:.2f}) the network <b>{verdict}</b> it by {abs(F['improvement_vs_persistence_pct']):.1f}%."
            + (f" The Phase-02 {p2['model'].replace('Regressor', '')} scored {p2['test_mae']:.2f} on the same test hours." if p2 else ""))

    section("Overfitting on the loss curves", "Overfitting = the training loss keeps falling while the validation loss turns upward.")
    a, b = st.columns(2)
    if B:
        bo = B["overfitting"]
        with a, card():
            titled("Baseline: no protection", "Big network, no dropout, no weight decay, no early stopping.")
            show(curves_fig(B["history"], bo), 340)
            finding(f"Validation loss is lowest at <b>epoch {bo['best_epoch']}</b>; by epoch {bo['epochs_run']} it is <b>{bo['val_rise_after_best_pct']:+.1f}%</b> higher "
                    f"while the training loss fell to {bo['final_train_loss']:.3f}. The network is memorising the training hours: <b>overfitting starts after epoch {bo['best_epoch']}</b>.")
    else:
        with a, card():
            titled("Baseline: no protection")
            st.caption("The baseline run was skipped (python dl/run.py --skip-baseline).")
    with b, card():
        titled("Final model: protected", "Optuna settings, dropout, weight decay, early stopping.")
        show(curves_fig(h, fo), 340)
        stop = f"Early stopping ended training after {h['epochs_run']} epochs (patience {T['patience']}) and put back the weights of epoch {h['best_epoch']}." \
            if h["stopped_early"] else f"Training ran all {h['epochs_run']} epochs and the weights of epoch {h['best_epoch']} were put back."
        finding(f"Lowest validation loss at <b>epoch {h['best_epoch']}</b>. {stop} Gap between validation and training loss at that epoch: "
                f"{fo['train_val_gap_at_best']:.3f}.")

    with card():
        titled("What we did about overfitting", "Each measure is a hyper-parameter or setting you can point to in the code.")
        bp = T["best_params"]
        html_table(pd.DataFrame([
            {"measure": "Dropout", "what it does": "switches off a share of units at random in training, so no unit can memorise alone", "our value": f"{bp['dropout']:g} (baseline 0)"},
            {"measure": "Weight decay (AdamW)", "what it does": "penalises large weights, which keeps the function smoother", "our value": f"{bp['weight_decay']:.2g} (baseline 0)"},
            {"measure": "Early stopping + best weights", "what it does": "stops when validation loss stops improving and restores the best epoch", "our value": f"patience {T['patience']}, best epoch {h['best_epoch']}"},
            {"measure": "Model size tuned", "what it does": "Optuna chooses depth and width; a smaller network has less capacity to memorise", "our value": f"{bp['n_layers']} layers × {bp['hidden_size']} units (baseline 3 × 256)"},
            {"measure": "Learning-rate schedule", "what it does": "halves the learning rate when validation loss stalls", "our value": R["model"]["scheduler"]},
            {"measure": "Chronological validation set", "what it does": "an honest check on LATER hours, with a 24-hour gap", "our value": f"{R['data']['rows_val']:,} rows"}]))
        st.write("")
    if B:
        with card():
            titled("Baseline against final model")
            bo = B["overfitting"]
            html_table(pd.DataFrame([
                {"run": "baseline-overfit", "dropout": B["hyperparameters"]["dropout"], "weight decay": B["hyperparameters"]["weight_decay"], "epochs run": bo["epochs_run"],
                 "best val loss": bo["best_val_loss"], "final val loss": bo["final_val_loss"], "final train loss": bo["final_train_loss"], "val loss after best": f"{bo['val_rise_after_best_pct']:+.1f}%"},
                {"run": "final-best", "dropout": bp["dropout"], "weight decay": round(bp["weight_decay"], 6), "epochs run": fo["epochs_run"],
                 "best val loss": fo["best_val_loss"], "final val loss": fo["final_val_loss"], "final train loss": fo["final_train_loss"], "val loss after best": f"{fo['val_rise_after_best_pct']:+.1f}%"}]))
            st.caption("The final model's weights are those of its best epoch; the baseline keeps the weights of its LAST epoch (nothing protects it).")
            st.write("")

    section("ANN deep learning model: results", "What the artificial neural network predicts, and how far off it is.")
    a, b = st.columns(2)
    with a, card():
        titled("The ANN that produced these results")
        st.code(f"input layer    {R['data']['features']['n_numeric']} numeric + hour and wind (sin, cos) + city embedding\n"
                f"hidden layers  {T['best_params']['n_layers']} × {T['best_params']['hidden_size']} units (Linear → BatchNorm → ReLU → Dropout)\n"
                f"output layer   1 unit: PM2.5 {config.HORIZON_HOURS} hours ahead", language="text")
        st.caption(f"{R['model']['parameters']['trainable']:,} trainable weights · {R['model']['loss']} loss · {R['model']['optimizer']}.")
        st.write("")
    with b, card():
        ann_forecast_table()

    a, b = st.columns(2)
    with a, card():
        titled("Test MAE: ANN against baselines", "Lower is better.")
        bars = {"Training mean": F["baselines"]["Training mean"]["mae"], "Persistence": persist["mae"]}
        if p2:
            bars[f"Phase 02 ({p2['model'].replace('Regressor', '')})"] = p2["test_mae"]
        bars["ANN (PyTorch)"] = test["mae"]
        html_table(pd.DataFrame([{"model": k, "test MAE (µg/m³)": round(v, 2)} for k, v in bars.items()]))
        st.write("")
    with b, card():
        titled("ANN test MAE by city", "µg/m³, best city first.")
        html_table(pd.DataFrame(F["per_city"]).sort_values("mae")[["city", "mae"]].round(2))
        st.write("")
    with card():
        city = st.selectbox("City", sorted(preds["city"].unique()), key="dl_city")
        titled(f"{city}: actual PM2.5 and ANN prediction", "The 24 most recent hours of the test period. error = actual − predicted.")
        g = preds[preds["city"] == city].sort_values("timestamp", ascending=False).head(24)
        g = g.assign(timestamp=g["timestamp"] + pd.Timedelta(hours=config.HORIZON_HOURS))
        html_table(g[["timestamp", "y_true", "y_pred", "residual"]].round({"y_true": 1, "y_pred": 1, "residual": 1}).rename(
            columns={"timestamp": "time forecast for", "y_true": "actual", "y_pred": "ANN prediction", "residual": "error"}), 24)
        st.write("")
    v = R["versions"]
    st.caption(f"PyTorch {v['torch']} · MLflow {v['mlflow']} · Optuna {v['optuna']} · trained {R['generated_at']} · {R['total_seconds']} s · seed {R['seed']}")



{"Overview": page_overview, "ETL pipeline": page_etl, "EDA": page_eda, "Air quality": page_air,
 "Weather": page_weather, "Cities": page_cities, "Data": page_data, "ML pipeline": page_ml_pipeline,
 "Model results": page_ml_results, "Forecast": page_forecast, "DL pipeline": page_dl_pipeline,
 "Tuning & MLflow": page_dl_tuning, "DL results": page_dl_results, "About": page_about}[page]()
