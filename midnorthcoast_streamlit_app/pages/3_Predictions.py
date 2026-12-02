import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app_shared import (
    load_model_bundle, load_raw_dataset, model_defaults, model_error,
    predict_availability, render_hero, require_auth,
)
from styles import CORAL, NAVY, TEAL, style_fig

st.set_page_config(page_title="Predictions | Mid North Coast", page_icon="💡", layout="wide")
require_auth()

render_hero(
    "Availability Predictor",
    "Describe a listing to estimate its chance of high availability over the next 90 days and its open nights over the year, or upload a CSV to score many listings.",
)

bundle = load_model_bundle()
raw = load_raw_dataset()
if bundle is None or raw is None:
    st.error("The saved model or the training data could not be loaded.")
    if model_error():
        st.code(model_error())
    st.stop()

threshold = bundle["threshold"]
suburbs = sorted(raw["neighbourhood_cleansed"].dropna().unique())
room_types = sorted(raw["room_type"].dropna().unique())


def span(col, fallback):
    s = pd.to_numeric(raw[col], errors="coerce") if col in raw.columns else pd.Series(dtype=float)
    if s.dropna().empty:
        return fallback
    return float(s.min()), float(s.max()), float(s.median())


tab_one, tab_batch = st.tabs(["🏠 Single listing", "📂 Batch CSV upload"])

# ------------------------------------------------------------------ single
with tab_one:
    with st.container(border=True):
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**📍 Location & category**")
                suburb = st.selectbox("Suburb", suburbs)
                room_type = st.selectbox("Room type", room_types)
                price_lo, price_hi, price_med = span("price_num", (0.0, 3000.0, 250.0))
                price_num = st.number_input("Nightly price ($)", 0.0, max(price_hi, 100.0), float(round(price_med)), step=10.0)
                min_n = st.number_input("Minimum nights", 1, 365, 2)
                max_n = st.number_input("Maximum nights", 1, 1125, 365)
            with c2:
                st.markdown("**🛏️ Capacity & layout**")
                accommodates = st.slider("Guests", 1, 16, 4)
                bedrooms = st.slider("Bedrooms", 0, 10, 2)
                beds = st.slider("Beds", 1, 14, 2)
                baths = st.number_input("Bathrooms", 0.5, 8.0, 1.0, step=0.5)
                am_lo, am_hi, am_med = span("amenities_count", (0.0, 100.0, 30.0))
                amenities_count = st.number_input("Total amenities listed", 0, int(max(am_hi, 10)), int(am_med))
            with c3:
                st.markdown("**⭐ Host & reviews**")
                superhost = st.checkbox("Superhost", True)
                verified = st.checkbox("Host identity verified", True)
                n_reviews = st.number_input("Number of reviews", 0, 2000, 24)
                rl, rh, rm = span("review_scores_rating", (0.0, 5.0, 4.8))
                rating = st.number_input("Review score rating", float(rl), float(rh), float(round(rm, 2)), step=0.05)

            st.markdown("**🌴 Key amenities**")
            a = st.columns(5)
            wifi = a[0].checkbox("Wi-Fi", True)
            ac = a[1].checkbox("Air conditioning", True)
            kitchen = a[2].checkbox("Kitchen", True)
            parking = a[3].checkbox("Parking", True)
            pool = a[4].checkbox("Pool", False)
            go_btn = st.form_submit_button("Predict availability", type="primary", use_container_width=True)

    if go_btn:
        row = model_defaults(suburb)   # typical values for anything not on the form
        row.update({
            "neighbourhood_cleansed": suburb, "room_type": room_type,
            "accommodates": accommodates, "baths_num": baths, "bedrooms": bedrooms, "beds": beds,
            "price_num": price_num, "minimum_nights": min_n, "maximum_nights": max_n,
            "host_is_superhost_bin": int(superhost), "host_identity_verified_bin": int(verified),
            "number_of_reviews": n_reviews, "review_scores_rating": rating,
            "amenities_count": amenities_count, "has_wifi": int(wifi), "has_ac": int(ac),
            "has_kitchen": int(kitchen), "has_parking": int(parking), "has_pool": int(pool),
        })
        res = predict_availability(pd.DataFrame([row])).iloc[0]
        prob, days, flag = res["prob_high_availability"], res["predicted_available_days"], int(res["high_availability_flag"])

        peer = raw[raw["neighbourhood_cleansed"] == suburb]["avail_days_365"] if "avail_days_365" in raw.columns else pd.Series(dtype=float)
        peer_txt = f" &nbsp;·&nbsp; {suburb} average <b>{peer.mean():.0f} days</b>" if len(peer) else ""
        verdict = "High availability expected" if flag else "Lower availability expected"

        st.markdown(
            f"""<div class="prediction-box">
            <div class="eyebrow">{verdict} <span class="badge">Trained model</span></div>
            <div class="price">{prob:.0%} <span>chance of high availability (next 90 days)</span></div>
            <div class="meta">Predicted open nights per year <b>{days:.0f} of 365</b>{peer_txt}
            &nbsp;·&nbsp; decision threshold {threshold:.2f}</div></div>""",
            unsafe_allow_html=True,
        )

        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=prob * 100, number={"suffix": "%"},
                    title={"text": "Probability of high availability"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": CORAL},
                           "threshold": {"line": {"color": NAVY, "width": 4}, "value": threshold * 100}},
                ))
                st.plotly_chart(style_fig(fig, 300), use_container_width=True)
        with g2:
            with st.container(border=True):
                fig = go.Figure(go.Bar(x=[days, 365 - days], y=["Year"], orientation="h",
                                       marker_color=[CORAL, TEAL], text=[f"{days:.0f} open", f"{365 - days:.0f} booked"],
                                       textposition="inside"))
                fig.update_layout(barmode="stack", title="Predicted open vs. booked nights", showlegend=False,
                                  xaxis=dict(range=[0, 365]), yaxis=dict(visible=False))
                st.plotly_chart(style_fig(fig, 300), use_container_width=True)

# ------------------------------------------------------------------ batch
with tab_batch:
    with st.container(border=True):
        st.markdown("#### Score many listings at once")
        st.caption("Upload a CSV (max 200 MB). Columns the model needs but your file lacks are filled with typical values.")
        feats = bundle["feature_columns"]
        template = raw[[c for c in feats if c in raw.columns]].head(5)
        st.download_button("⬇️ Download CSV template", template.to_csv(index=False).encode(),
                           "prediction_template.csv", "text/csv")

        up = st.file_uploader("Upload listings CSV", type=["csv"])
        if up is not None:
            try:
                data = pd.read_csv(up)
                preds = predict_availability(data)
            except Exception as e:
                st.error(f"Could not score that file: {e}")
                st.stop()
            out = pd.concat([data.reset_index(drop=True), preds], axis=1)
            st.success(f"Scored {len(out):,} listings.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Avg predicted open nights", f"{preds['predicted_available_days'].mean():.0f}")
            m2.metric("Flagged high availability", f"{preds['high_availability_flag'].mean():.0%}")
            m3.metric("Avg probability", f"{preds['prob_high_availability'].mean():.0%}")
            st.dataframe(out.head(500), use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download predictions (CSV)", out.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")
