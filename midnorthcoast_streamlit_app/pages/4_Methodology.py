import streamlit as st
from app_shared import load_metrics, render_hero, render_kpi_card, require_auth

st.set_page_config(page_title="Methodology | Mid North Coast", page_icon="📘", layout="wide")
require_auth()

render_hero(
    "Methodology & Validation",
    "How the data was prepared, how the model was built and tested, and how to use the results responsibly.",
)

metrics = load_metrics()


def pick(*keys):
    for k in keys:
        if k in metrics:
            return metrics[k]
    return None


r2, rmse, mae, n = pick("r2", "r2_score", "test_r2"), pick("rmse", "test_rmse"), pick("mae", "test_mae"), pick("n_samples", "train_rows")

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