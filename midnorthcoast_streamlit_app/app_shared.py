"""Shared helpers: data loading, model loading, auth, UI components, prediction engine."""
import base64
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin

from styles import inject_css

ROOT = Path(__file__).parent
DATA_CANDIDATES = [
    ROOT / "data" / "listings_clean.csv",
    ROOT / "data" / "listings.csv",
    ROOT / "listings_clean.csv",
    ROOT / "listings.csv",
]
MODEL_CANDIDATES = [ROOT / "model.joblib", ROOT / "models" / "model.joblib"]
METRICS_CANDIDATES = [ROOT / "metrics.json", ROOT / "models" / "metrics.json"]
LOGIN_IMAGE_CANDIDATES = [ROOT / "assets" / "login_bg.jpg", ROOT / "assets" / "login_bg.png"]

AMENITY_FLAGS = [
    "wifi", "air_conditioning", "kitchen", "free_parking",
    "pool", "waterfront", "washer", "pets_allowed",
]
TRUE_VALUES = ["t", "true", "1", "yes"]



class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Same transformer as in train_model.py. It must exist here so joblib can load the model."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        acc = pd.to_numeric(df.get("accommodates", 1.0), errors="coerce").fillna(1.0).clip(lower=1.0)
        price = pd.to_numeric(df.get("price_num", 300.0), errors="coerce").fillna(300.0).clip(lower=0.0)
        min_n = pd.to_numeric(df.get("minimum_nights", 2.0), errors="coerce").fillna(2.0).clip(lower=1.0)
        max_n = pd.to_numeric(df.get("maximum_nights", 365.0), errors="coerce").fillna(365.0)
        max_n = np.maximum(max_n, min_n)
        flag_sum = np.zeros(len(df), dtype=float)
        for fc in ["has_wifi", "has_ac", "has_pool", "has_kitchen", "has_parking"]:
            if fc in df.columns:
                flag_sum += pd.to_numeric(df[fc], errors="coerce").fillna(0.0).to_numpy()
        df["price_per_guest"] = price / acc
        df["amenity_flag_sum"] = flag_sum
        df["stay_flexibility_ratio"] = np.log1p(max_n / min_n)
        return df


_MODEL_ERROR = {"msg": None}


def model_error():
    return _MODEL_ERROR["msg"]

# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading market data...")
def load_dataset() -> pd.DataFrame:
    # Try known names first, then every CSV in the project, and keep the first
    # one that actually has a price column.
    paths = [p for p in DATA_CANDIDATES if p.exists()]
    paths += [p for p in ROOT.glob("**/*.csv") if p not in paths]
    if not paths:
        st.error("No listings CSV found. Put it in `data/listings.csv`.")
        st.stop()

    df, seen = None, {}
    for p in paths:
        try:
            cand = pd.read_csv(p, low_memory=False)
        except Exception:
            continue
        seen[p.name] = list(cand.columns)[:12]
        lower = {c.strip().lower(): c for c in cand.columns}
        price_col = next((lower[a] for a in ("price", "price_num", "nightly_price", "price_aud") if a in lower), None)
        if price_col is not None:
            # map this project's column names onto the names the app uses
            aliases = {
                "price": ("price", "price_num", "nightly_price", "price_aud"),
                "bathrooms": ("bathrooms", "baths_num", "baths"),
                "review_scores_rating": ("review_scores_rating", "rating", "review_rating", "review_score"),
                "host_is_superhost": ("host_is_superhost", "superhost", "is_superhost"),
                "property_type": ("property_type",),
                "number_of_reviews": ("number_of_reviews", "reviews"),
                "availability_365": ("availability_365", "availability"),
                "instant_bookable": ("instant_bookable",),
            }
            rename = {}
            for target, options in aliases.items():
                src = next((lower[o] for o in options if o in lower), None)
                if src is not None and src != target:
                    rename[src] = target
            df = cand.rename(columns=rename)
            break

    if df is None:
        st.error("None of the CSV files in this folder has a `price` column.")
        st.write("Files found and their first columns:", seen)
        st.stop()

    if df["price"].dtype == object:
        df["price"] = pd.to_numeric(
            df["price"].astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce"
        )
    df = df[df["price"] > 0].copy()

    for col in ["accommodates", "bedrooms", "beds", "bathrooms", "review_scores_rating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if col != "review_scores_rating":
                df[col] = df[col].fillna(df.groupby("room_type")[col].transform("median"))
                df[col] = df[col].fillna(df[col].median())
    # Optional columns this dataset may not have: add them so pages keep working.
    # Numeric ones stay empty (NaN) so the UI can show "n/a" instead of fake values.
    if "property_type" not in df.columns:
        df["property_type"] = df["room_type"] if "room_type" in df.columns else "Unknown"
    for col in ["review_scores_rating", "number_of_reviews", "availability_365", "bathrooms"]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["host_is_superhost", "instant_bookable"]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["neighbourhood_cleansed", "room_type", "property_type"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if path is None:
        _MODEL_ERROR["msg"] = "model.joblib was not found in the app folder."
        return None
    try:
        import sys
        import joblib
        main = sys.modules.get("__main__")
        if main is not None and not hasattr(main, "DomainFeatureEngineer"):
            setattr(main, "DomainFeatureEngineer", DomainFeatureEngineer)
        return joblib.load(path)
    except Exception as e:
        _MODEL_ERROR["msg"] = f"{type(e).__name__}: {e}"
        return None


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    path = next((p for p in METRICS_CANDIDATES if p.exists()), None)
    if path is None:
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


# ---------------------------------------------------------------- UI parts
def render_hero(title: str, subtitle: str, eyebrow: str = "Mid North Coast · NSW, Australia") -> None:
    st.markdown(
        f"""<div class="hero"><div class="eyebrow">{eyebrow}</div>
        <h1>{title}</h1><p>{subtitle}</p></div>""",
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, caption: str = "") -> None:
    st.markdown(
        f"""<div class="kpi"><div class="label">{label}</div>
        <div class="value">{value}</div><div class="cap">{caption}</div></div>""",
        unsafe_allow_html=True,
    )


def render_chips(items: list[tuple[str, str]]) -> None:
    html = "".join(f'<span class="chip">{k}: <b>{v}</b></span>' for k, v in items)
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------- auth
def _credentials() -> tuple[str, str]:
    try:
        return st.secrets["auth"]["username"], st.secrets["auth"]["password"]
    except Exception:
        return os.getenv("APP_USER", "admin"), os.getenv("APP_PASS", "midnorth2026")


def _scene_svg() -> str:
    """Illustrated beach + hotel scene used when no photo is supplied."""
    windows = "".join(
        f"<rect x='{185 + c * 52}' y='{372 + r * 62}' width='30' height='38' rx='3' "
        f"fill='{'#FFD98A' if (r * 7 + c * 3) % 4 else '#9CC7D8'}'/>"
        for r in range(5) for c in range(6)
    )
    fronds = "".join(
        f"<ellipse cx='1330' cy='430' rx='110' ry='16' fill='#1D6B55' transform='rotate({a} 1330 430)'/>"
        for a in (-150, -110, -70, -30, 10, 30)
    )
    return f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 900' preserveAspectRatio='xMidYMid slice'>
<defs>
<linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#0E2A47'/><stop offset='.5' stop-color='#E5805F'/><stop offset='1' stop-color='#FBD9A6'/></linearGradient>
<linearGradient id='sea' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#2A7C99'/><stop offset='1' stop-color='#14506E'/></linearGradient>
</defs>
<rect width='1600' height='560' fill='url(#sky)'/>
<circle cx='1000' cy='500' r='95' fill='#FFE3A3'/>
<rect y='520' width='1600' height='220' fill='url(#sea)'/>
<rect x='930' y='540' width='140' height='8' rx='4' fill='#FFE3A3' opacity='.7'/>
<rect x='955' y='566' width='90' height='7' rx='3' fill='#FFE3A3' opacity='.55'/>
<rect x='975' y='590' width='50' height='6' rx='3' fill='#FFE3A3' opacity='.4'/>
<path d='M0 700 Q400 660 800 700 T1600 690 V900 H0Z' fill='#EBCF9B'/>
<path d='M0 760 Q500 730 900 765 T1600 750 V900 H0Z' fill='#E0BF86'/>
<rect x='150' y='330' width='360' height='400' fill='#F7F1E6'/>
<rect x='130' y='312' width='400' height='26' fill='#0E2A47'/>
<rect x='270' y='650' width='80' height='80' fill='#0E2A47'/>
{windows}
<rect x='1322' y='430' width='16' height='300' fill='#6B4A2B' transform='rotate(4 1330 730)'/>
{fronds}
</svg>"""


def _login_background_css() -> str:
    for p in LOGIN_IMAGE_CANDIDATES:
        if p.exists():
            mime = "image/png" if p.suffix == ".png" else "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode()
            url = f"data:{mime};base64,{b64}"
            break
    else:
        url = "data:image/svg+xml;utf8," + quote(_scene_svg())
    return f"""
    .stApp {{ background: linear-gradient(rgba(14,42,71,.35), rgba(14,42,71,.55)), url("{url}") center/cover fixed; }}
    section[data-testid="stSidebar"], header[data-testid="stHeader"] {{ display:none; }}
    div[data-testid="stForm"] {{ background: rgba(255,255,255,.94); border-radius: 22px; padding: 26px 28px;
                                 box-shadow: 0 18px 50px rgba(0,0,0,.35); border: none; }}
    .login-title {{ text-align:center; color:white; margin: 8vh 0 18px; }}
    .login-title h1 {{ color:white !important; font-size:2.8rem; margin:0; }}
    .login-title p {{ color:#FBD9A6; letter-spacing:.2em; text-transform:uppercase; font-size:.8rem; }}
    """


def _render_login() -> None:
    st.markdown(f"<style>{_login_background_css()}</style>", unsafe_allow_html=True)
    st.markdown(
        """<div class="login-title"><p>Mid North Coast · NSW</p>
        <h1>Stay Smart. Price Right.</h1></div>""",
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        with st.form("login_form"):
            st.markdown("### Host sign in")
            user = st.text_input("Username")
            pw = st.text_input("Password", type="password")
            go = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if go:
            u, p = _credentials()
            if user == u and pw == p:
                st.session_state["authenticated"] = True
                st.session_state["user"] = user
                st.rerun()
            else:
                st.error("Incorrect username or password.")


def _render_signout() -> None:
    """Sign-out button with a per-page key; a duplicate in the same run is skipped, not fatal."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        page_id = getattr(ctx, "page_script_hash", "") or "main"
    except Exception:
        page_id = "main"
    try:
        if st.button("Sign out", use_container_width=True, key=f"signout_{page_id}"):
            st.session_state.clear()
            st.rerun()
    except Exception as e:  # st.rerun uses a BaseException, so it is not caught here
        if "Duplicate" not in type(e).__name__:
            raise


def require_auth() -> None:
    inject_css()
    if st.session_state.get("authenticated"):
        with st.sidebar:
            st.markdown(
                '<div class="brand">Mid North Coast<small>Rate Intelligence</small></div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Signed in as **{st.session_state.get('user', 'host')}**")
            _render_signout()
        return
    _render_login()
    st.stop()


# ---------------------------------------------------------------- prediction engine
DEFAULT_INPUTS = {
    "minimum_nights": 2, "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.0,
    "number_of_reviews": 0, "review_scores_rating": 4.8, "availability_365": 200,
    "host_is_superhost": "f", "instant_bookable": "f",
    "wifi": 1, "air_conditioning": 0, "kitchen": 1, "free_parking": 1,
    "pool": 0, "waterfront": 0, "washer": 1, "pets_allowed": 0,
}


def predict_prices(inputs: pd.DataFrame) -> tuple[pd.Series, str]:
    """Return (predicted nightly prices, source label). Uses the saved model when its
    schema matches, otherwise a market-calibrated fallback."""
    df = load_dataset()
    bundle = load_model_bundle()
    X = inputs.copy().reset_index(drop=True)

    for col, val in DEFAULT_INPUTS.items():
        if col not in X.columns:
            X[col] = val
    for col in ["neighbourhood_cleansed", "room_type", "property_type"]:
        if col not in X.columns:
            X[col] = df[col].mode().iloc[0]
    if "amenity_count" not in X.columns:
        X["amenity_count"] = X[AMENITY_FLAGS].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)

    if bundle is not None:
        try:
            is_dict = isinstance(bundle, dict)
            model = bundle["model"] if is_dict and "model" in bundle else bundle
            cols = bundle.get("feature_columns") if is_dict else None
            log_target = bundle.get("log_target", False) if is_dict else False
            Xm = X.copy()
            if cols:
                for c in cols:
                    if c not in Xm.columns:
                        Xm[c] = 0
                Xm = Xm[cols]
            raw = np.asarray(model.predict(Xm), dtype=float)
            pred = np.expm1(raw) if log_target else raw
            if np.all(np.isfinite(pred)) and np.all(pred > 0):
                return pd.Series(pred, index=inputs.index), "Trained model"
        except Exception:
            pass

    med = df.groupby("neighbourhood_cleansed")["price"].median()
    base = X["neighbourhood_cleansed"].map(med).fillna(df["price"].median())
    room_mult = np.where(X["room_type"].astype(str).str.contains("Entire"), 1.0, 0.58)
    acc = pd.to_numeric(X["accommodates"], errors="coerce").fillna(4)
    bed = pd.to_numeric(X["bedrooms"], errors="coerce").fillna(1)
    cap_adj = 1 + 0.11 * np.maximum(acc - 2, 0) + 0.08 * np.maximum(bed - 1, 0)
    amen_adj = (
        1 + 0.14 * pd.to_numeric(X["pool"], errors="coerce").fillna(0)
        + 0.18 * pd.to_numeric(X["waterfront"], errors="coerce").fillna(0)
        + 0.015 * X["amenity_count"]
    )
    sup = np.where(X["host_is_superhost"].astype(str).str.lower().isin(TRUE_VALUES), 1.05, 1.0)
    pred = base * room_mult * cap_adj * amen_adj * sup
    return pd.Series(pred.values, index=inputs.index), "Market-calibrated estimate"


# ---------------------------------------------------------------- availability models
@st.cache_data(show_spinner=False)
def load_raw_dataset():
    """The training CSV with its original column names (price_num, baths_num, ...)."""
    paths = [p for p in DATA_CANDIDATES if p.exists()] + list(ROOT.glob("**/*.csv"))
    for p in paths:
        try:
            cand = pd.read_csv(p, low_memory=False)
        except Exception:
            continue
        if "avail_days_365" in cand.columns or "price_num" in cand.columns:
            return cand
    return None


def model_defaults(suburb: str) -> dict:
    """Typical values (suburb median, else overall median) for model inputs not on the form."""
    raw, bundle = load_raw_dataset(), load_model_bundle()
    cols = [c for c in bundle["num_features"] if c in raw.columns]
    nums = raw[cols].apply(pd.to_numeric, errors="coerce")
    overall = nums.median()
    local = nums[raw["neighbourhood_cleansed"] == suburb].median()
    return local.fillna(overall).fillna(0).to_dict()


def predict_availability(inputs: pd.DataFrame) -> pd.DataFrame:
    """Run both saved models. Missing model columns are filled with dataset typical values."""
    bundle, raw = load_model_bundle(), load_raw_dataset()
    X = inputs.copy().reset_index(drop=True)
    feats = bundle["feature_columns"]
    for c in feats:
        if c not in X.columns:
            if raw is not None and c in raw.columns:
                X[c] = raw[c].mode().iloc[0] if c in bundle["cat_features"] else pd.to_numeric(raw[c], errors="coerce").median()
            else:
                X[c] = np.nan
    X = X[feats]
    prob = bundle["clf_model"].predict_proba(X)[:, 1]
    days = np.clip(bundle["reg_model"].predict(X), 0, 365)
    return pd.DataFrame({
        "prob_high_availability": np.round(prob, 4),
        "predicted_available_days": np.round(days, 1),
        "high_availability_flag": (prob >= bundle["threshold"]).astype(int),
    })
