import plotly.express as px
import streamlit as st
from app_shared import load_dataset, render_chips, render_hero, require_auth
from styles import HEAT_SCALE, COASTAL_PALETTE, style_fig

st.set_page_config(page_title="Explore Market | Mid North Coast", page_icon="🧭", layout="wide")
require_auth()

render_hero(
    "Explore the Market",
    "Slice listings by suburb, property type, and budget to uncover local pricing patterns.",
)

df = load_dataset()
suburbs = sorted(df["neighbourhood_cleansed"].unique())
room_types = sorted(df["room_type"].unique())
min_p, max_p = int(df["price"].min()), int(min(df["price"].max(), 2000))
max_p = max(max_p, min_p + 50)

with st.container(border=True):
    st.markdown("#### 🎚️ Filters")
    f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.4, 0.9])
    with f1:
        sel_sub = st.multiselect("Suburb", suburbs, default=suburbs[:5])
    with f2:
        sel_room = st.multiselect("Room type", room_types, default=room_types)
    with f3:
        price_rng = st.slider("Nightly price ($)", min_p, max_p, (min_p, max_p), step=10)
    with f4:
        min_guests = st.number_input("Min. guests", 1, 16, 1)

flt = df.copy()
if sel_sub:
    flt = flt[flt["neighbourhood_cleansed"].isin(sel_sub)]
if sel_room:
    flt = flt[flt["room_type"].isin(sel_room)]
flt = flt[flt["price"].between(*price_rng) & (flt["accommodates"] >= min_guests)]

if flt.empty:
    st.warning("No listings match these filters. Try widening the suburb or price range.")
    st.stop()

st.markdown("<br>", unsafe_allow_html=True)
render_chips([
    ("Matching", f"{len(flt):,} of {len(df):,}"),
    ("Median", f"${flt['price'].median():,.0f}"),
    ("Range (10–90%)", f"${flt['price'].quantile(.1):,.0f} – ${flt['price'].quantile(.9):,.0f}"),
    ("Avg rating", f"{flt['review_scores_rating'].mean():.2f}" if flt["review_scores_rating"].notna().any() else "n/a"),
])

tab_heat, tab_scatter, tab_table = st.tabs(["🔥 Heatmap", "🔵 Price vs. Size", "📋 Listings"])

with tab_heat:
    with st.container(border=True):
        h = flt[flt["bedrooms"].between(0, 6)].copy()
        h["bed_label"] = h["bedrooms"].astype(int).astype(str) + " BR"
        pivot = h.pivot_table(
            index="neighbourhood_cleansed", columns="bed_label", values="price", aggfunc="median"
        ).round(0)
        pivot = pivot[sorted(pivot.columns, key=lambda c: int(c.split()[0]))] if not pivot.empty else pivot
        if pivot.empty:
            st.info("Not enough bedroom variety in this selection for a heatmap.")
        else:
            fig = px.imshow(
                pivot, text_auto=".0f", aspect="auto", color_continuous_scale=HEAT_SCALE,
                title="Median nightly price · suburb × bedrooms ($)",
                labels={"x": "Bedrooms", "y": "", "color": "Median ($)"},
            )
            st.plotly_chart(style_fig(fig, 440), use_container_width=True)

with tab_scatter:
    with st.container(border=True):
        sample = flt.sample(min(len(flt), 2500), random_state=7)
        fig = px.scatter(
            sample, x="accommodates", y="price", color="room_type", opacity=0.6,
            hover_name="name" if "name" in sample.columns else None,
            title="Nightly price vs. guest capacity (sampled)",
            labels={"accommodates": "Guests", "price": "Nightly price ($)", "room_type": "Room type"},
            color_discrete_sequence=COASTAL_PALETTE,
        )
        st.plotly_chart(style_fig(fig, 440), use_container_width=True)

with tab_table:
    t1, t2 = st.columns([1, 1.4])
    with t1:
        with st.container(border=True):
            st.markdown("#### Suburb benchmarks")
            s = (
                flt.groupby("neighbourhood_cleansed")
                .agg(Listings=("price", "count"), Median=("price", "median"),
                     Mean=("price", "mean"), Rating=("review_scores_rating", "mean"))
                .sort_values("Listings", ascending=False).reset_index()
                .rename(columns={"neighbourhood_cleansed": "Suburb"})
            )
            st.dataframe(
                s, hide_index=True, use_container_width=True, height=380,
                column_config={
                    "Median": st.column_config.NumberColumn(format="$%.0f"),
                    "Mean": st.column_config.NumberColumn(format="$%.0f"),
                    "Rating": st.column_config.ProgressColumn(min_value=0, max_value=5, format="%.2f"),
                },
            )
    with t2:
        with st.container(border=True):
            st.markdown("#### Matching listings")
            cols = [c for c in ["name", "neighbourhood_cleansed", "room_type", "accommodates",
                                "bedrooms", "bathrooms", "price", "review_scores_rating"] if c in flt.columns]
            st.dataframe(
                flt[cols].head(200), hide_index=True, use_container_width=True, height=380,
                column_config={
                    "price": st.column_config.NumberColumn("Price", format="$%.0f"),
                    "review_scores_rating": st.column_config.NumberColumn("Rating", format="%.2f"),
                },
            )
            st.download_button(
                "⬇️ Download filtered listings (CSV)", flt[cols].to_csv(index=False).encode(),
                "filtered_listings.csv", "text/csv",
            )