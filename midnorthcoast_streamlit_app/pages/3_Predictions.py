import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app_shared import (
    AMENITY_FLAGS, load_dataset, predict_prices, render_hero, require_auth,
)
from styles import CORAL, NAVY, TEAL, style_fig

st.set_page_config(page_title="Predictions | Mid North Coast", page_icon="💡", layout="wide")
require_auth()

render_hero(
    "Nightly Rate Predictor",
    "Describe a property and get a recommended nightly rate, or upload a CSV to price many listings at once.",
)

df = load_dataset()
suburbs = sorted(df["neighbourhood_cleansed"].unique())
room_types = sorted(df["room_type"].unique())
property_types = sorted(df["property_type"].unique())

tab_one, tab_batch = st.tabs(["🏠 Single listing", "📂 Batch CSV upload"])

# ------------------------------------------------------------------ single
with tab_one:
    with st.container(border=True):
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**📍 Location & category**")
                neighbourhood = st.selectbox("Suburb", suburbs)
                room_type = st.selectbox("Room type", room_types)
                property_type = st.selectbox("Property type", property_types)
                minimum_nights = st.number_input("Minimum nights", 1, 90, 2)
            with c2:
                st.markdown("**🛏️ Capacity & layout**")
                accommodates = st.slider("Guests", 1, 16, 4)
                bedrooms = st.slider("Bedrooms", 0, 10, 2)
                beds = st.slider("Beds", 1, 14, 2)
                bathrooms = st.number_input("Bathrooms", 0.5, 8.0, 1.0, step=0.5)
            with c3:
                st.markdown("**⭐ Host & quality**")
                review_score = st.slider("Review score", 1.0, 5.0, 4.85, step=0.05)
                n_reviews = st.number_input("Number of reviews", 0, 1000, 24)
                availability = st.slider("Days available / year", 0, 365, 210)
                superhost = st.checkbox("Superhost", True)
                instant = st.checkbox("Instant bookable", True)

            st.markdown("**🌴 Amenities**")
            a = st.columns(4)
            flags = {
                "wifi": a[0].checkbox("Wi-Fi", True),
                "air_conditioning": a[0].checkbox("Air conditioning", True),
                "kitchen": a[1].checkbox("Full kitchen", True),
                "free_parking": a[1].checkbox("Free parking", True),
                "pool": a[2].checkbox("Pool / spa", False),
                "waterfront": a[2].checkbox("Beach / waterfront", False),
                "washer": a[3].checkbox("Washer & dryer", True),
                "pets_allowed": a[3].checkbox("Pet friendly", False),
            }
            go_btn = st.form_submit_button("Estimate nightly rate", type="primary", use_container_width=True)

    if go_btn:
        row = {
            "neighbourhood_cleansed": neighbourhood, "room_type": room_type, "property_type": property_type,
            "accommodates": accommodates, "bedrooms": bedrooms, "beds": beds, "bathrooms": bathrooms,
            "minimum_nights": minimum_nights, "number_of_reviews": n_reviews,
            "review_scores_rating": review_score, "availability_365": availability,
            "host_is_superhost": "t" if superhost else "f", "instant_bookable": "t" if instant else "f",
            **{k: int(v) for k, v in flags.items()},
        }
        prices, source = predict_prices(pd.DataFrame([row]))
        est = float(prices.iloc[0])
        low, high = est * 0.88, est * 1.12

        comp = df[(df["neighbourhood_cleansed"] == neighbourhood) & (df["room_type"] == room_type)]["price"]
        comp_med = comp.median() if len(comp) else df["price"].median()
        delta = (est - comp_med) / comp_med * 100

        st.markdown(
            f"""<div class="prediction-box">
            <div class="eyebrow">Recommended nightly rate <span class="badge">{source}</span></div>
            <div class="price">${est:,.0f} <span>AUD / night</span></div>
            <div class="meta">Competitive band <b>${low:,.0f} – ${high:,.0f}</b> &nbsp;·&nbsp;
            {neighbourhood} median <b>${comp_med:,.0f}</b> ({delta:+.1f}%)</div></div>""",
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            fig = go.Figure()
            fig.add_vrect(x0=low, x1=high, fillcolor=TEAL, opacity=0.18, line_width=0,
                          annotation_text="±12% band", annotation_position="top left")
            fig.add_trace(go.Histogram(x=comp if len(comp) > 5 else df["price"], nbinsx=30,
                                       marker_color="#B7C9D6", name="Comparable listings"))
            fig.add_vline(x=est, line_color=CORAL, line_width=3, annotation_text="Your estimate")
            fig.add_vline(x=comp_med, line_color=NAVY, line_dash="dash", annotation_text="Local median",
                          annotation_position="bottom right")
            fig.update_layout(title="Where your rate sits among comparable listings", showlegend=False,
                              xaxis_title="Nightly price ($)", yaxis_title="Listings")
            st.plotly_chart(style_fig(fig, 340), use_container_width=True)

# ------------------------------------------------------------------ batch
with tab_batch:
    with st.container(border=True):
        st.markdown("#### Price many listings at once")
        st.caption("Upload a CSV (max 200 MB). Missing columns are filled with sensible defaults.")

        template = pd.DataFrame([{
            "neighbourhood_cleansed": suburbs[0], "room_type": room_types[0], "property_type": property_types[0],
            "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.0, "minimum_nights": 2,
            "number_of_reviews": 20, "review_scores_rating": 4.8, "availability_365": 200,
            "host_is_superhost": "t", "instant_bookable": "t", **{k: 0 for k in AMENITY_FLAGS},
        }])
        st.download_button("⬇️ Download CSV template", template.to_csv(index=False).encode(),
                           "prediction_template.csv", "text/csv")

        up = st.file_uploader("Upload listings CSV", type=["csv"])
        if up is not None:
            try:
                data = pd.read_csv(up)
            except Exception as e:
                st.error(f"Could not read that file: {e}")
                st.stop()
            prices, source = predict_prices(data)
            out = data.copy()
            out["predicted_price"] = prices.round(2).values
            out["low_estimate"] = (prices * 0.88).round(2).values
            out["high_estimate"] = (prices * 1.12).round(2).values

            st.success(f"Priced {len(out):,} listings · source: {source}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Average predicted rate", f"${prices.mean():,.0f}")
            m2.metric("Lowest", f"${prices.min():,.0f}")
            m3.metric("Highest", f"${prices.max():,.0f}")
            st.dataframe(out.head(500), use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download predictions (CSV)", out.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")