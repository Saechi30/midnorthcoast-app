import streamlit as st
from app_shared import load_metrics, render_hero, render_kpi_card, require_auth

st.set_page_config(page_title="Methodology | Mid North Coast", page_icon="📘", layout="wide")
require_auth()

render_hero(
    "Methodology & Validation",
    "How the data was prepared, how the model was built and tested, and how to use the results responsibly.",
)

metrics = load_metrics()


def _flatten(d, path=()):
    """Yield (path_tuple, number) for every numeric value, including nested dicts."""
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _flatten(v, path + (str(k),))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield path, d


def _norm(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def find_metric(endings):
    """Find a metric by name anywhere in metrics.json (case-insensitive, nested allowed).
    Prefers entries labelled test / holdout / validation."""
    hits = [(p, v) for p, v in _flatten(metrics) if any(_norm(p[-1]).endswith(e) for e in endings)]
    if not hits:
        return None
    pref = [h for h in hits if any(w in _norm("".join(h[0])) for w in ("test", "holdout", "valid"))]
    return (pref or hits)[0][1]


r2 = find_metric(("r2", "r2score", "rsquared"))
rmse = find_metric(("rmse", "rootmeansquarederror"))
mae = find_metric(("mae", "meanabsoluteerror"))
n = find_metric(("nsamples", "trainrows", "nrows", "trainingrecords", "ntrain"))

m = st.columns(4)
with m[0]:
    render_kpi_card("R² (holdout)", f"{float(r2):.3f}" if r2 is not None else "n/a", "Variance explained")
with m[1]:
    render_kpi_card("RMSE", f"${float(rmse):,.2f}" if rmse is not None else "n/a", "Typical error, penalises misses")
with m[2]:
    render_kpi_card("MAE", f"${float(mae):,.2f}" if mae is not None else "n/a", "Average absolute error")
with m[3]:
    render_kpi_card("Training records", f"{int(n):,}" if n is not None else "n/a", "Cleaned listings")

if not metrics:
    st.info("No `metrics.json` found, so metric cards show n/a. Save your notebook's test metrics to `metrics.json`.")

st.markdown("<br>", unsafe_allow_html=True)

tab_data, tab_model, tab_use = st.tabs(["🧹 Data & Features", "🤖 Model & Validation", "🧭 Using the Results"])

STEPS = {
    tab_data: [
        ("Data ingestion & cleaning",
         ["Stripped currency symbols and separators from price; removed zero or corrupt rates.",
          "Capped extreme luxury outliers for charts while keeping large coastal estates in training.",
          "Median-imputed `bedrooms`, `bathrooms`, `beds` within each `room_type`."]),
        ("Feature engineering",
         ["Encoded `neighbourhood_cleansed` to capture suburb-level price differences.",
          "Added capacity ratios such as guests per bedroom and bathrooms per bedroom.",
          "Included trust signals (Superhost, Instant Book, rating) and coastal amenities (pool, waterfront, A/C)."]),
    ],
    tab_model: [
        ("Model architecture",
         ["Tree-based ensemble regressor saved as `model.joblib` and loaded by the app.",
          "Captures non-linear interactions between location, capacity and amenities."]),
        ("Validation",
         ["Evaluated on a held-out test split never seen during training.",
          "Metrics (R², RMSE, MAE) are read live from `metrics.json`.",
          "Predictions come with a ±12% competitive band to support seasonal adjustment."]),
    ],
    tab_use: [
        ("Refresh cadence",
         ["Retrain whenever new seasonal calendar snapshots arrive so peak and off-peak baselines stay calibrated."]),
        ("Human in the loop",
         ["Treat results as benchmarks. Adjust for local events, school holidays and minimum-stay rules before publishing a rate."]),
    ],
}

for tab, steps in STEPS.items():
    with tab:
        cols = st.columns(len(steps))
        for i, (col, (title, bullets)) in enumerate(zip(cols, steps), start=1):
            with col:
                with st.container(border=True):
                    st.markdown(f'<span class="step-num">{i}</span><span class="serif" style="font-size:1.3rem">{title}</span>',
                                unsafe_allow_html=True)
                    st.markdown("\n".join(f"- {b}" for b in bullets))

if metrics:
    with st.expander("Inspect raw metrics.json"):
        st.json(metrics)
