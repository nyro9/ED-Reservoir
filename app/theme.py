"""The two looks: darkroom glass (dark) and lightbox (light), as colour tokens and page CSS.

The theme follows the viewer's Light / Dark switch, so it is built on every run, never at import time.
"""
from types import SimpleNamespace

import streamlit as st


def _dark():
    BG, INK, INK2, INK3 = "#15171C", "#E9ECF1", "#A3AAB5", "#6E7682"
    HI, GLASS, EDGE, TRACK, CODE_BG = "#FFFFFF", "rgba(255,255,255,0.035)", "rgba(255,255,255,0.10)", \
        "rgba(255,255,255,0.07)", "rgba(255,255,255,0.07)"
    LINE, GRID, AXIS = "rgba(255,255,255,0.09)", "rgba(255,255,255,0.06)", "rgba(255,255,255,0.12)"
    CTRL, CTRL_EDGE, FILM, FILM_HOLE = "#2A2E37", "#3A3F49", "#0B0C0F", "#23262D"
    SAFE = "#F2553B"
    MEM = "#E9ECF1"
    BLUE, GREEN = "#5F8BD6", "#B9821E"
    CLASS_COLORS = ["#5F8BD6", "#2BA383", "#B9821E", "#D2627F", "#9B7ADB"]
    GREY1, GREY2 = "#6E7682", "#4A5059"
    CLAY_SCALE = [[0, "#1D2027"], [0.06, "#343A46"], [0.3, "#8E98AA"], [1, "#FFFFFF"]]
    DIVERGING = [[0, "#5F8BD6"], [0.5, "#1D2027"], [1, "#F4F6F9"]]
    MEM_RAMP = ["#B8BFCA", "#CDD3DB", "#DDE1E7", "#ECEEF2", "#FFFFFF"]
    SPECK_RGB = (233, 236, 241)
    return locals()


def _light():
    BG, INK, INK2, INK3 = "#ECEEF0", "#15171C", "#4A515C", "#7A818C"
    HI, GLASS, EDGE, TRACK, CODE_BG = "#0B0C0F", "rgba(255,255,255,0.55)", "rgba(0,0,0,0.08)", \
        "rgba(0,0,0,0.07)", "rgba(0,0,0,0.05)"
    LINE, GRID, AXIS = "rgba(0,0,0,0.08)", "rgba(0,0,0,0.06)", "rgba(0,0,0,0.14)"
    CTRL, CTRL_EDGE, FILM, FILM_HOLE = "#FFFFFF", "#D3D7DC", "#F7F7F4", "#DADDD8"
    SAFE = "#D63A22"
    MEM = "#15171C"
    BLUE, GREEN = "#3F6FB0", "#A86F06"
    CLASS_COLORS = ["#3F6FB0", "#A86F06", "#0E9384", "#5B3CC4", "#BE3F6B"]
    GREY1, GREY2 = "#8A919B", "#B9BEC5"
    CLAY_SCALE = [[0, "#E4E6EA"], [0.06, "#C7CCD3"], [0.3, "#6B7380"], [1, "#0B0C0F"]]
    DIVERGING = [[0, "#3F6FB0"], [0.5, "#E4E6EA"], [1, "#0B0C0F"]]
    MEM_RAMP = ["#7A818C", "#5A616C", "#3D434C", "#262A31", "#0B0C0F"]
    SPECK_RGB = (21, 23, 28)
    return locals()


def current():
    """Colour tokens for the viewer's current theme."""
    try:
        mode = st.context.theme.type or "dark"
    except Exception:  # noqa: BLE001
        mode = "dark"
    dark = mode != "light"
    th = SimpleNamespace(DARK=dark, **(_dark() if dark else _light()))
    th.CLAY = th.MEM
    th.FAMILY_COLOR = {"memristor": th.MEM, "leaky": th.BLUE, "time_surface": th.GREEN,
                        "log_counts": th.GREY1, "counts": th.GREY2}
    th.INK_SCALE = [[0, "rgba(0,0,0,0)"], [1, th.INK]]
    th.FONT = dict(family="'Hanken Grotesk', -apple-system, BlinkMacSystemFont, Helvetica Neue, sans-serif",
                   size=12, color=th.INK2)
    return th


def inject_css(th):
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&display=swap');
:root {{ --bg:{th.BG}; --ink:{th.INK}; --ink2:{th.INK2}; --ink3:{th.INK3}; --line:{th.LINE}; --safe:{th.SAFE}; --hi:{th.HI};
  --glass:{th.GLASS}; --edge:{th.EDGE}; --track:{th.TRACK}; --film:{th.FILM}; --hole:{th.FILM_HOLE}; }}
.stApp {{ background: var(--bg); }}
html, body, .stApp, .stMarkdown, button, input, label, p, li, h1, h2, h3 {{
  font-family: 'Hanken Grotesk', -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif; color: var(--ink); }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu {{ display: none !important; }}
.block-container {{ max-width: 1120px; padding: 2.2rem 1.5rem 6rem; position: relative; z-index: 1; }}
h2 {{ font-size: 30px !important; font-weight: 600 !important; letter-spacing: -0.02em; line-height: 1.2 !important;
  margin: 0 0 .45em !important; padding: 0 !important; color: var(--ink) !important; }}
h3 {{ font-size: 18px !important; font-weight: 600 !important; margin: 2em 0 .4em !important; padding: 0 !important;
  color: var(--ink) !important; }}
a {{ color: var(--ink) !important; }}
code {{ background: {th.CODE_BG}; color: var(--ink2) !important; padding: 1px 6px; border-radius: 5px; font-size: .86em; }}

/* real camera events, still, behind everything */
.stApp::before {{ content: ""; position: fixed; left: 0; top: 0; width: calc(100vw + 900px);
  height: calc(100vh + 600px); z-index: 0; pointer-events: none;
  background-image: var(--specks); background-size: 900px 600px; opacity: {'.28' if th.DARK else '.16'}; }}

.mark {{ font-size: 30px; font-weight: 600; letter-spacing: -0.03em; color: var(--hi); }}
.lede {{ font-size: 18px; line-height: 1.6; color: var(--ink2); max-width: 580px; margin: 4px 0 0; }}
.body {{ font-size: 15.5px; line-height: 1.6; color: var(--ink2); max-width: 640px; }}
.note {{ font-size: 13.5px; line-height: 1.55; color: var(--ink3); max-width: 700px; }}
.note code {{ color: var(--ink3) !important; }}
.gap {{ height: 48px; }}

/* smoked glass */
.glass, [data-testid="stPlotlyChart"], [data-testid="stExpander"] details {{
  background: var(--glass); border: 1px solid var(--edge); border-radius: 18px;
  backdrop-filter: blur(14px) saturate(120%); -webkit-backdrop-filter: blur(14px) saturate(120%);
  }}
[data-testid="stPlotlyChart"] {{ padding: 0; overflow: hidden; }}
.glass {{ padding: 26px 26px 22px; }}

/* contact sheet: film strip with sprocket holes */
.st-key-contact {{ background: var(--film); border-radius: 6px; padding: 26px 14px;
  background-image: radial-gradient(circle, var(--hole) 3.4px, transparent 4px), radial-gradient(circle, var(--hole) 3.4px, transparent 4px);
  background-size: 22px 14px, 22px 14px; background-position: 4px 6px, 4px calc(100% - 6px);
  background-repeat: repeat-x, repeat-x; }}
.st-key-contact [data-testid="stPlotlyChart"] {{ background: transparent; border: none; backdrop-filter: none; box-shadow: none; padding: 0; }}

.facts {{ display: grid; grid-template-columns: repeat(var(--cols, 3), 1fr); gap: 26px; margin: 6px 0; }}
.fact .v {{ font-size: 36px; font-weight: 600; letter-spacing: -0.03em; line-height: 1; color: var(--hi);
  font-variant-numeric: tabular-nums; }}
.fact .l {{ font-size: 13.5px; color: var(--ink2); margin-top: 8px; line-height: 1.45; }}

.guess-label {{ font-size: 14px; color: var(--ink3); }}
.guess {{ font-size: 48px; font-weight: 700; letter-spacing: -0.035em; line-height: 1.05; margin: 4px 0 8px;
  text-transform: capitalize; color: var(--safe); }}
.verdict {{ font-size: 15px; color: var(--ink2); margin-bottom: 22px; }}
.verdict b {{ color: var(--ink); font-weight: 600; }}
.prob {{ display: grid; grid-template-columns: 92px 1fr 40px; align-items: center; gap: 12px; margin: 9px 0; font-size: 14px; }}
.prob .name {{ text-transform: capitalize; color: var(--ink3); }}
.prob .track {{ height: 6px; background: var(--track); border-radius: 3px; overflow: hidden; }}
.prob .fill {{ height: 100%; background: var(--ink3); border-radius: 3px; }}
.prob.top .fill {{ background: var(--safe); }}
.prob.top .name {{ color: var(--ink); font-weight: 600; }}
.prob .p {{ text-align: right; font-variant-numeric: tabular-nums; color: var(--ink2); }}

.qa {{ display: grid; grid-template-columns: 1fr 1.7fr; gap: 24px; padding: 15px 0; border-top: 1px solid var(--line); }}
.qa:first-child {{ border-top: none; padding-top: 0; }}
.qa .q {{ font-size: 16px; font-weight: 600; }}
.qa .a {{ font-size: 15px; color: var(--ink2); line-height: 1.55; }}
.qa .a b {{ color: var(--hi); font-weight: 600; }}

[data-baseweb="tab-list"], [role="tablist"] {{ margin-top: 18px; gap: 26px; border-bottom: 1px solid var(--line); background: transparent; }}
[data-baseweb="tab"] {{ background: transparent !important; padding: 10px 0 !important; height: auto; }}
[role="tab"] p {{ font-size: 15px !important; color: var(--ink3) !important; font-weight: 500; }}
[role="tab"]:hover p {{ color: var(--ink2) !important; }}
[role="tab"][aria-selected="true"] p {{ color: var(--hi) !important; }}
[data-baseweb="tab-highlight"] {{ background: var(--hi) !important; height: 1px !important; }}
[data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stTabs"] [role="tabpanel"] {{ padding-top: 34px; }}

.st-key-appearance button {{ padding: .3rem .8rem !important; }}
.stButton > button, [data-testid="stPopover"] button {{ border-radius: 999px; border: 1px solid var(--edge);
  background: var(--glass); color: var(--ink); font-weight: 500; padding: .42rem 1.1rem; box-shadow: none;
  backdrop-filter: blur(10px); }}
.stButton > button:hover, [data-testid="stPopover"] button:hover {{ border-color: var(--ink3); color: var(--hi); }}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {{ background: var(--ink) !important;
  border-color: var(--ink) !important; }}
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p {{ color: var(--bg) !important; font-weight: 600; }}
*:focus-visible {{ outline: 2px solid var(--ink) !important; outline-offset: 2px; }}

[data-testid="stExpander"] summary p {{ font-size: 14.5px; color: var(--ink2); }}
[data-testid="stWidgetLabel"] p {{ font-size: 13.5px !important; color: var(--ink2) !important; }}
.stAlert {{ background: var(--glass); border: 1px solid var(--edge); border-radius: 12px; }}

@media (max-width: 760px) {{
  .facts {{ grid-template-columns: 1fr 1fr; }}
  .qa {{ grid-template-columns: 1fr; gap: 6px; }}
  .guess {{ font-size: 36px; }}
}}
</style>
""", unsafe_allow_html=True)
