"""Look of the demo: colours, the page header, badges and cards.

Display only. Nothing here reads a claim or changes a decision; the base colours are set in
``.streamlit/config.toml`` and this module adds the few things Streamlit has no widget for.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO, ICON = ASSETS / "logo.svg", ASSETS / "icon.svg"

BLUE, BLUE_2, INK, MUTED, LINE, SURFACE = "#00008F", "#1F3FD0", "#14193A", "#5B6380", "#D9DEED", "#F3F5FB"
# tone -> (text, background, border)
TONES = {
    "ok": ("#14633B", "#E7F6EE", "#A9DCC0"),
    "warn": ("#8A4A00", "#FFF3E0", "#F3CF9B"),
    "bad": ("#8F1D17", "#FDECEB", "#F1B5B0"),
    "alert": ("#FFFFFF", "#B3261E", "#B3261E"),
    "info": (BLUE, "#E8EBFA", "#BFC7EE"),
    "skip": ("#555B70", "#EEF0F5", "#D9DEED"),
}
DECISION_TONE = {"covered": "ok", "not_covered": "bad", "undetermined": "skip"}
ROUTE_TONE = {"automatic": "info", "human_review": "warn", "fraud_review": "alert"}
# colour of the decision card's edge: the route when a person must look, otherwise the decision
EDGE = {"ok": "#1A7F4B", "warn": "#B25E00", "bad": "#B3261E", "alert": "#B3261E", "info": BLUE, "skip": "#8A90A6"}

CSS = f"""
<style>
.block-container {{padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px;}}
/* the app should read as a product: no Streamlit menu, deploy button, coloured top line or footer */
#MainMenu, footer, .stAppDeployButton, [data-testid="stMainMenu"], [data-testid="stDecoration"],
[data-testid="stAppDeployButton"] {{display: none !important;}}
[data-testid="stHeader"] {{background: transparent;}}
.vc-eyebrow {{font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; color: {MUTED}; font-weight: 600;}}
h1, h2, h3, h4 {{color: {INK}; letter-spacing: -0.01em;}}
h3 {{font-size: 1.2rem !important; padding-bottom: 0.3rem !important;}}

/* page header */
.vc-header {{display: flex; align-items: center; gap: 14px; background: {BLUE}; color: #fff; border-radius: 12px;
             padding: 14px 20px; margin-bottom: 16px;}}
.vc-header img {{height: 42px; width: 42px; background: #fff; border-radius: 10px; padding: 5px;}}
.vc-header .vc-h-title {{font-size: 1.35rem; font-weight: 700; line-height: 1.2;}}
.vc-header .vc-h-title span {{font-weight: 400; opacity: .75; margin: 0 8px;}}
.vc-header .vc-h-sub {{font-size: .88rem; opacity: .85;}}
.vc-header .vc-h-right {{margin-left: auto; display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end;}}
.vc-header .vc-h-tag {{border: 1px solid rgba(255,255,255,.45); border-radius: 999px; padding: 3px 12px; font-size: .78rem;
                      white-space: nowrap;}}

/* badges and chips */
.vc-badge {{display: inline-block; border-radius: 999px; padding: 3px 12px; margin: 2px 6px 2px 0; font-size: .82rem;
            font-weight: 600; border: 1px solid; white-space: nowrap; line-height: 1.5;}}
.vc-badge.vc-lg {{font-size: .95rem; padding: 5px 16px;}}
.vc-chip {{display: inline-block; border-radius: 999px; padding: 2px 9px; margin: 3px 0; font-size: .74rem; border: 1px solid;
           white-space: nowrap; line-height: 1.5;}}
.vc-arrow {{color: #9AA1B9; margin: 0 2px; font-size: .65rem;}}
.vc-strip {{margin: 2px 0 6px 0; line-height: 2;}}

/* decision card */
.vc-decision {{display: flex; flex-wrap: wrap; align-items: center; gap: 18px; background: #fff; border: 1px solid {LINE};
               border-left: 8px solid; border-radius: 12px; padding: 16px 22px; margin-bottom: 12px;
               box-shadow: 0 1px 3px rgba(20,25,58,.06);}}
.vc-decision .vc-eyebrow {{font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: {MUTED};}}
.vc-decision .vc-d-title {{font-size: 1.45rem; font-weight: 700; color: {INK}; line-height: 1.3; margin-bottom: 6px;}}
.vc-kpis {{margin-left: auto; display: flex; gap: 12px; flex-wrap: wrap;}}
.vc-kpi {{background: {SURFACE}; border-radius: 10px; padding: 8px 16px; min-width: 120px;}}
.vc-kpi .vc-k-label {{font-size: .74rem; text-transform: uppercase; letter-spacing: .05em; color: {MUTED};}}
.vc-kpi .vc-k-value {{font-size: 1.3rem; font-weight: 700; color: {INK};}}
.vc-kpi .vc-k-value small {{font-size: .8rem; font-weight: 400; color: {MUTED};}}

/* generic cards */
.vc-card {{background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: 12px 16px; margin: 0 0 10px 0;}}
.vc-card .vc-c-head {{display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-weight: 600; color: {INK};}}
.vc-card .vc-c-head .vc-right {{margin-left: auto; font-weight: 400; color: {MUTED}; font-size: .82rem;}}
.vc-card .vc-c-body {{margin-top: 6px; color: #2A3050; font-size: .93rem;}}
.vc-card .vc-c-foot {{margin-top: 6px; color: {MUTED}; font-size: .8rem; overflow-wrap: anywhere;}}
.vc-card code, .vc-src code {{background: {SURFACE}; color: {BLUE}; border-radius: 5px; padding: 1px 6px; font-size: .82rem;}}
.vc-num {{display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 50%;
          background: {BLUE}; color: #fff; font-size: .8rem; font-weight: 700; flex: none;}}
.vc-kv {{display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px;}}
.vc-kv .vc-kv-item {{flex: 1 1 auto; background: {SURFACE}; border-radius: 8px; padding: 7px 12px;}}
.vc-kv .vc-k-label {{display: block; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; color: {MUTED};
                    white-space: nowrap;}}
.vc-kv .vc-k-value {{display: block; font-weight: 600; color: {INK}; white-space: nowrap;}}
.vc-quote {{border-left: 3px solid {LINE}; padding: 2px 0 2px 12px; color: #2A3050; font-style: italic; margin: 6px 0 10px 0;}}
.vc-meter {{height: 6px; border-radius: 3px; background: #E4E8F3; overflow: hidden; margin-top: 8px;}}
.vc-meter div {{height: 100%; border-radius: 3px; background: {BLUE};}}

/* trace */
.vc-trace {{display: grid; grid-template-columns: 26px minmax(120px, 1.2fr) auto 3fr auto; gap: 4px 12px; align-items: center;
            padding: 7px 4px; border-bottom: 1px solid #EDF0F7; font-size: .9rem;}}
.vc-trace .vc-t-ms {{color: {MUTED}; font-variant-numeric: tabular-nums; white-space: nowrap;}}
.vc-trace .vc-t-note {{color: {MUTED}; font-size: .82rem; overflow-wrap: anywhere;}}

/* source inspector, documents, fraud gauge */
.vc-src {{border: 1px solid #BFC7EE; border-radius: 10px; padding: 12px 14px; margin: 6px 0 12px 0; background: #F6F7FD;}}
.vc-doc {{font-family: ui-monospace, Consolas, monospace; font-size: .85rem; white-space: pre-wrap;
          background: #FBFBF7; color: #222; border-radius: 8px; padding: 10px 12px; border: 1px solid #DDD;}}
.vc-doc mark {{background: #FFE066; padding: 1px 2px;}}
.vc-gauge {{position: relative; height: 22px; border-radius: 11px; overflow: hidden; margin: 4px 0 2px 0;
            background: linear-gradient(90deg,#CFEEDD 0%,#CFEEDD 30%,#FFE2B8 30%,#FFE2B8 60%,#F8C9C5 60%,#F8C9C5 100%);}}
.vc-needle {{position: absolute; top: -3px; width: 4px; height: 28px; background: {INK}; border-radius: 2px;}}
.vc-gauge-scale {{display: flex; font-size: .74rem; color: {MUTED}; margin-bottom: 10px;}}
.vc-bar {{height: 8px; border-radius: 4px; background: #B3261E;}}
.vc-hbar {{display: grid; grid-template-columns: 110px 1fr 44px; gap: 10px; align-items: center; margin: 7px 0; font-size: .9rem;}}
.vc-hbar .vc-track {{height: 10px; border-radius: 5px; background: #E4E8F3; overflow: hidden;}}
.vc-hbar .vc-fill {{height: 100%; border-radius: 5px; background: {BLUE};}}
.vc-hbar .vc-val {{text-align: right; font-variant-numeric: tabular-nums; font-weight: 600;}}

/* Streamlit widgets */
[data-testid="stMetric"] {{background: #fff; min-height: 134px;}}
[data-testid="stMetricLabel"] {{color: {MUTED};}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{color: {MUTED};}}
.stTabs [data-baseweb="tab"] {{font-weight: 600;}}
</style>"""


def _data_uri(path: Path) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()


def install() -> None:
    """Inject the stylesheet and put the logo in the sidebar. Call once per run, after set_page_config."""
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        st.logo(str(LOGO), size="large", icon_image=str(ICON))
    except Exception:  # an older Streamlit: the header below still carries the brand
        pass


def header(view: str, subtitle: str = "Explainable auto-claim decisions, with every fact traced to its source") -> None:
    st.markdown(
        f'<div class="vc-header"><img src="{_data_uri(ICON)}" alt="VeriClaim"/>'
        f'<div><div class="vc-h-title">VeriClaim<span>/</span>{html.escape(view)}</div>'
        f'<div class="vc-h-sub">{html.escape(subtitle)}</div></div>'
        '<div class="vc-h-right"><span class="vc-h-tag">Team Outliers</span>'
        '<span class="vc-h-tag">Synthetic data only</span></div></div>', unsafe_allow_html=True)


def badge(text: str, tone: str = "info", large: bool = False) -> str:
    fg, bg, line = TONES.get(tone, TONES["info"])
    return (f'<span class="vc-badge{" vc-lg" if large else ""}" style="color:{fg};background:{bg};border-color:{line}">'
            f'{html.escape(text)}</span>')


def chip(text: str, tone: str = "skip") -> str:
    fg, bg, line = TONES.get(tone, TONES["skip"])
    return f'<span class="vc-chip" style="color:{fg};background:{bg};border-color:{line}">{html.escape(text)}</span>'


def card(head: str, body: str = "", foot: str = "", right: str = "") -> str:
    """One card. ``head``, ``body``, ``foot`` and ``right`` are HTML: escape user text before passing it."""
    return ('<div class="vc-card"><div class="vc-c-head">' + head + (f'<span class="vc-right">{right}</span>' if right else "")
            + "</div>" + (f'<div class="vc-c-body">{body}</div>' if body else "")
            + (f'<div class="vc-c-foot">{foot}</div>' if foot else "") + "</div>")


def kpi(label: str, value: str, note: str = "") -> str:
    return (f'<div class="vc-kpi"><div class="vc-k-label">{html.escape(label)}</div><div class="vc-k-value">{html.escape(value)}'
            + (f" <small>{html.escape(note)}</small>" if note else "") + "</div></div>")


def key_values(pairs: list[tuple[str, str]]) -> str:
    return '<div class="vc-kv">' + "".join(
        f'<span class="vc-kv-item"><span class="vc-k-label">{html.escape(k)}</span>'
        f'<span class="vc-k-value">{html.escape(str(v))}</span></span>' for k, v in pairs) + "</div>"


def hbar(label: str, value: float, maximum: float = 1.0) -> str:
    return (f'<div class="vc-hbar"><div>{html.escape(label)}</div><div class="vc-track"><div class="vc-fill" '
            f'style="width:{100 * max(0.0, min(value / maximum, 1.0)):.0f}%"></div></div><div class="vc-val">{value:.2f}</div></div>')
