"""Visual theme for the Mid North Coast app: 'Golden Hour' palette."""
import streamlit as st

NAVY = "#0E2A47"
TEAL = "#1F8A9E"
CORAL = "#F26B4F"
GOLD = "#E8B04B"
SAND = "#F7F1E6"
INK = "#14263A"

COASTAL_PALETTE = [TEAL, CORAL, GOLD, NAVY, "#7CC6B8", "#B7C9D6", "#C8553D", "#4F6D7A"]
HEAT_SCALE = ["#FBF3E4", "#F6C98B", "#F2895F", "#B8442F", "#5C1F1A"]

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; color: {INK}; }}
h1, h2, h3, .serif {{ font-family: 'DM Serif Display', serif !important; color: {NAVY}; letter-spacing: .2px; }}
.stApp {{ background: {SAND}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; max-width: 1280px; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, #17436B 100%); }}
section[data-testid="stSidebar"] * {{ color: #EAF2F7 !important; }}
section[data-testid="stSidebar"] .stButton > button {{
    background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.25); border-radius: 10px;
}}
section[data-testid="stSidebar"] .stButton > button:hover {{ background: {CORAL}; border-color: {CORAL}; }}
.brand {{ font-family: 'DM Serif Display', serif; font-size: 1.35rem; line-height: 1.1; padding: 6px 0 2px; }}
.brand small {{ display:block; font-family:'Inter',sans-serif; font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; opacity:.7; }}

/* Hero */
.hero {{
    position: relative; overflow: hidden; border-radius: 22px; padding: 30px 36px; margin-bottom: 22px;
    background: linear-gradient(120deg, {NAVY} 0%, #1B5E86 55%, {TEAL} 100%); color: white;
    box-shadow: 0 10px 30px rgba(14,42,71,.22);
}}
.hero::after {{
    content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
    background: radial-gradient(circle, {GOLD} 0%, rgba(242,107,79,.55) 55%, rgba(242,107,79,0) 72%); opacity:.85;
}}
.hero h1 {{ color: white !important; margin: 0 0 6px 0; font-size: 2.3rem; }}
.hero p {{ margin: 0; max-width: 680px; font-size: 1.02rem; color: #D6E8F0; }}
.hero .eyebrow {{ font-size:.72rem; letter-spacing:.18em; text-transform:uppercase; color:{GOLD}; font-weight:700; margin-bottom:6px; }}

/* KPI cards */
.kpi {{
    background: white; border-radius: 16px; padding: 18px 20px; border: 1px solid #EADFCB;
    border-left: 6px solid {CORAL}; box-shadow: 0 4px 14px rgba(14,42,71,.06); height: 100%;
}}
.kpi .label {{ font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; color:#6B7C8C; font-weight:700; }}
.kpi .value {{ font-family:'DM Serif Display',serif; font-size:2rem; color:{NAVY}; margin:2px 0; }}
.kpi .cap {{ font-size:.82rem; color:#5B6B7A; }}

/* Insight chips */
.chip {{ display:inline-block; background:#FFF; border:1px solid #EADFCB; border-radius:999px; padding:7px 14px;
        margin:0 8px 8px 0; font-size:.88rem; }}
.chip b {{ color:{CORAL}; }}

/* Bordered containers act as cards */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: white; border-radius: 18px !important; border: 1px solid #EADFCB !important;
    box-shadow: 0 4px 14px rgba(14,42,71,.05);
}}

/* Tabs */
button[data-baseweb="tab"] {{ font-weight: 600; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {CORAL}; }}
div[data-baseweb="tab-highlight"] {{ background-color: {CORAL} !important; }}

/* Primary buttons */
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], .stDownloadButton > button {{
    background: linear-gradient(90deg, {CORAL}, #F58A52); border: none; color: white; font-weight: 700;
    border-radius: 12px; padding: .6rem 1rem;
}}

/* Prediction result */
.prediction-box {{
    border-radius: 20px; padding: 26px 30px; margin-top: 18px; color: white;
    background: linear-gradient(120deg, {NAVY}, #1B5E86); box-shadow: 0 10px 30px rgba(14,42,71,.25);
}}
.prediction-box .eyebrow {{ font-size:.75rem; letter-spacing:.16em; text-transform:uppercase; color:{GOLD}; font-weight:700; }}
.prediction-box .price {{ font-family:'DM Serif Display',serif; font-size:3rem; margin:4px 0; }}
.prediction-box .price span {{ font-size:1rem; font-family:'Inter'; opacity:.8; }}
.prediction-box .meta {{ color:#D6E8F0; font-size:.95rem; }}
.badge {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:.72rem; font-weight:700;
         background:rgba(255,255,255,.16); margin-left:8px; }}

/* Step cards (methodology) */
.step-num {{ display:inline-flex; width:34px; height:34px; border-radius:50%; background:{CORAL}; color:white;
            align-items:center; justify-content:center; font-weight:700; margin-right:10px; }}
"""


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def style_fig(fig, height: int = 380):
    fig.update_layout(
        height=height,
        template="simple_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=13),
        title=dict(font=dict(family="DM Serif Display, serif", size=19, color=NAVY), x=0.01),
        margin=dict(l=10, r=10, t=56, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0),
        hoverlabel=dict(bgcolor=NAVY, font_color="white"),
    )
    fig.update_xaxes(gridcolor="#EFE6D4", zeroline=False)
    fig.update_yaxes(gridcolor="#EFE6D4", zeroline=False)
    return fig
