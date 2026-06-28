"""Shared visual language for the Track B crisis monitor."""

from __future__ import annotations


COLORS = {
    "background": "#080C12",
    "panel": "#0D1420",
    "border": "#1C2A3D",
    "cyan": "#00D4FF",
    "green": "#00E676",
    "amber": "#FFB300",
    "red": "#FF4444",
    "purple": "#B388FF",
    "text": "#E8F0FA",
    "muted": "#8FA3BE",
    "dim": "#4A6080",
}

PLOTLY_TEMPLATE = {
    "template": "plotly_dark",
    "paper_bgcolor": COLORS["background"],
    "plot_bgcolor": COLORS["panel"],
    "font": {"color": COLORS["text"], "family": "monospace", "size": 11},
    "margin": {"l": 32, "r": 20, "t": 35, "b": 30},
    "hoverlabel": {"bgcolor": COLORS["panel"], "font": {"family": "monospace"}},
}

GLOBAL_CSS = f"""
<style>
:root {{ color-scheme: dark; }}
.stApp {{ background: {COLORS['background']}; color: {COLORS['text']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #090F18; border-right: 1px solid {COLORS['border']}; }}
.block-container {{ max-width: 1920px; padding: 1rem 1.25rem 2rem; }}
.section-header {{
  color: {COLORS['muted']}; font: 600 0.72rem/1.2 monospace;
  letter-spacing: .12em; margin: .75rem 0 .35rem; text-transform: uppercase;
}}
.metric-strip {{ display:grid; grid-template-columns:repeat(4,1fr); gap:.35rem; }}
.metric-chip {{
  background:{COLORS['panel']}; border:1px solid {COLORS['border']}; border-radius:6px;
  padding:.45rem; text-align:center; font-family:monospace;
}}
.metric-chip small {{ color:{COLORS['dim']}; display:block; font-size:.58rem; }}
.metric-chip strong {{ color:{COLORS['cyan']}; font-size:.82rem; }}
.alert-log {{ max-height:150px; overflow-y:auto; padding:.35rem; background:{COLORS['panel']};
  border:1px solid {COLORS['border']}; border-radius:6px; }}
.top-shell {{ background:{COLORS['panel']}; border:1px solid {COLORS['border']};
  border-radius:10px; padding:.85rem 1.1rem; margin-bottom:.8rem; }}
@keyframes pulse-glow {{ from {{ box-shadow:0 0 8px #FF444440; }} to {{ box-shadow:0 0 28px #FF4444A0; }} }}
@keyframes pulse-text {{ from {{ opacity:.72; }} to {{ opacity:1; }} }}
</style>
"""


def cps_css(cps: float) -> str:
    """Return dynamic tint/glow CSS for the current crisis score."""
    if cps < 30:
        tint, glow = "rgba(0,230,118,.018)", COLORS["green"]
    elif cps < 60:
        tint, glow = "rgba(255,179,0,.028)", COLORS["amber"]
    else:
        tint, glow = "rgba(255,68,68,.055)", COLORS["red"]
    animation = "animation:pulse-glow 1s infinite alternate;" if cps >= 80 else ""
    return f"""<style>
    .stApp {{ background:linear-gradient({tint},{tint}),{COLORS['background']} !important; }}
    .crisis-glow {{ border-color:{glow} !important; {animation} }}
    </style>"""
