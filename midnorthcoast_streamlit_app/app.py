import streamlit as st
from app_shared import require_auth

st.set_page_config(page_title="Mid North Coast Rate Intelligence", page_icon="🌅", layout="wide")

require_auth()
st.switch_page("pages/1_Dashboard.py")
