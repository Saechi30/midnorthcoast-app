import streamlit as st
from app_shared import load_metrics, render_hero, render_kpi_card, require_auth

st.set_page_config(page_title="Methodology | Mid North Coast", page_icon="📘", layout="wide")
require_auth()
import pandas as pd
import plotly.express as px
import streamlit as st
from app_shared import load_metrics, render_hero, render_kpi_card, require_auth
from styles import COASTAL_PALETTE, CORAL, HEAT_SCALE, TEAL, style_fig

st.set_page_config(page_title="Methodology | Mid North Coast", page_icon="📘", layout="wide")
require_auth()

render_hero(
    "Methodology & Validation",
    "Two Random Forest models: one classifies high availability, one predicts open nights per year. Everything below is read from the saved evaluation.",
)

metrics = load_metrics()
if not metrics:
    st.warning("`metrics.json` was not found. Run `train_model.py` and upload the file.")
    st.stop()

cm = metrics.get("classification", {}).get("model", {})
cb = metrics.get("classification", {}).get("baseline_majority", {})
rm = metrics.get("regression", {}).get("model", {})
rb = metrics.get("regression", {}).get("baseline_mean", {})


def f(d, k, fmt="{:.3f}"):
    return fmt.format(d[k]) if k in d else "n/a"


tab_over, tab_perf, tab_feat, tab_proc = st.tabs(["📊 Results", "🎯 Model vs. Baseline", "🔑 Key Drivers", "🧪 Process"])

with tab_over:
    st.markdown(f"#### Regression · {metrics.get('target_reg', 'avail_days_365')} (days)")
    k = st.columns(4)
    with k[0]:
        render_kpi_card("R² (test)", f(rm, "r2"), f"Baseline {f(rb, 'r2')}")
    with k[1]:
        render_kpi_card("MAE", f(rm, "mae", "{:.1f} days"), f"Baseline {f(rb, 'mae', '{:.1f}')} days")
    with k[2]:
        render_kpi_card("RMSE", f(rm, "rmse", "{:.1f} days"), f"Baseline {f(rb, 'rmse', '{:.1f}')} days")
    with k[3]:
        render_kpi_card("Test rows", f"{metrics.get('test_rows', 'n/a')}", f"Train rows {metrics.get('train_rows', 'n/a')}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"#### Classification · {metrics.get('target_clf', 'high_avail_90')}")
    k = st.columns(4)
    with k[0]:
        render_kpi_card("ROC-AUC", f(cm, "roc_auc"), "0.50 = random guessing")
    with k[1]:
        render_kpi_card("F1", f(cm, "f1"), f"Baseline {f(cb, 'f1')}")
    with k[2]:
        render_kpi_card("Precision", f(cm, "precision"), "Flagged that were right")
    with k[3]:
        render_kpi_card("Recall", f(cm, "recall"), "High-availability caught")

    if "target_std_test" in metrics and "rmse" in rm:
        st.info(
            f"Open nights vary by about {metrics['target_std_test']:.0f} days (standard deviation) in the test set. "
            f"The model's typical error is about {rm['rmse']:.0f} days, so treat predictions as indicative estimates, not exact figures."
        )

with tab_perf:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Classifier vs. majority-class baseline")
            keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
            tbl = pd.DataFrame({"Metric": keys,
                                "Model": [cm.get(x) for x in keys],
                                "Baseline": [cb.get(x) for x in keys]})
            st.dataframe(tbl, hide_index=True, use_container_width=True)
    with c2:
        with st.container(border=True):
            st.markdown("#### Regressor vs. mean-predictor baseline")
            keys = ["r2", "mae", "rmse"]
            tbl = pd.DataFrame({"Metric": keys,
                                "Model": [rm.get(x) for x in keys],
                                "Baseline": [rb.get(x) for x in keys]})
            st.dataframe(tbl, hide_index=True, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            matrix = cm.get("confusion_matrix")
            if matrix:
                fig = px.imshow(matrix, text_auto=True, color_continuous_scale=HEAT_SCALE,
                                x=["Predicted low", "Predicted high"], y=["Actual low", "Actual high"],
                                title=f"Confusion matrix (threshold {metrics.get('threshold', 0.5)})")
                fig.update_coloraxes(showscale=False)
                st.plotly_chart(style_fig(fig, 360), use_container_width=True)
    with c4:
        with st.container(border=True):
            sample = metrics.get("actual_vs_predicted_sample")
            if sample:
                sdf = pd.DataFrame(sample)
                fig = px.scatter(sdf, x="actual", y="predicted", title="Actual vs. predicted open nights (test sample)",
                                 labels={"actual": "Actual days", "predicted": "Predicted days"},
                                 color_discrete_sequence=[CORAL])
                fig.add_shape(type="line", x0=0, y0=0, x1=365, y1=365, line=dict(color=TEAL, dash="dash"))
                st.plotly_chart(style_fig(fig, 360), use_container_width=True)

with tab_feat:
    c1, c2 = st.columns(2)
    for col, key, title in [(c1, "feature_importance_clf", "Drivers of high availability"),
                            (c2, "feature_importance_reg", "Drivers of open nights per year")]:
        with col:
            with st.container(border=True):
                items = metrics.get(key)
                if items:
                    d = pd.DataFrame(items).sort_values("importance")
                    fig = px.bar(d, x="importance", y="feature", orientation="h", title=title,
                                 labels={"importance": "Importance", "feature": ""},
                                 color_discrete_sequence=[COASTAL_PALETTE[0]])
                    fig.update_traces(marker_cornerradius=5)
                    st.plotly_chart(style_fig(fig, 460), use_container_width=True)

with tab_proc:
    steps = [
        ("Data & split", [
            f"Dataset of {metrics.get('dataset_rows', 'n/a')} Mid North Coast listings from `{metrics.get('source_file', 'sample_data.csv')}`.",
            f"{metrics.get('evaluation_split', '80/20 held-out test split')}. All scores shown are on the held-out test rows."]),
        ("Features", [
            "Numeric: capacity, price, stay rules, host profile, amenity flags, reviews, and location (median-imputed, standardised).",
            "Categorical: suburb and room type (one-hot encoded).",
            "Engineered: price per guest, amenity flag sum, and a stay-flexibility ratio built from minimum and maximum nights."]),
        ("Models & tuning", [
            "Random Forest classifier (balanced class weights) and Random Forest regressor.",
            "Hyperparameters chosen by 5-fold cross-validation (ROC-AUC for the classifier, RMSE for the regressor).",
            f"Classification threshold tuned on out-of-fold predictions to maximise F1 (selected: {metrics.get('threshold', 'n/a')})."]),
        ("Baselines & use", [
            "Compared against a majority-class classifier and a mean-value regressor to show the real lift.",
            "Use predictions as decision support. Re-train when new calendar snapshots arrive."]),
    ]
    cols = st.columns(2)
    for i, (title, bullets) in enumerate(steps):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f'<span class="step-num">{i + 1}</span><span class="serif" style="font-size:1.3rem">{title}</span>',
                            unsafe_allow_html=True)
                st.markdown("\n".join(f"- {b}" for b in bullets))

with st.expander("Inspect raw metrics.json"):
    st.json(metrics)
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
