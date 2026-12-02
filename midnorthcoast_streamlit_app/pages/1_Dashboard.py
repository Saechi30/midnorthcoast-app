import plotly.express as px
import streamlit as st
from app_shared import load_dataset, render_chips, render_hero, render_kpi_card, require_auth, TRUE_VALUES
from styles import COASTAL_PALETTE, style_fig

st.set_page_config(page_title="Dashboard | Mid North Coast", page_icon="📊", layout="wide")
require_auth()

render_hero(
    "Market Dashboard",
    "Pricing benchmarks, supply mix, and host performance across the Mid North Coast at a glance.",
)

df = load_dataset()

total = len(df)
median_price = df["price"].median()
mean_price = df["price"].mean()
has_rating = df["review_scores_rating"].notna().any()
has_super = df["host_is_superhost"].notna().any()
avg_rating = df["review_scores_rating"].mean()
superhost = df["host_is_superhost"].astype(str).str.lower().isin(TRUE_VALUES).mean() * 100

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Active Listings", f"{total:,}", "Properties in the dataset")
with k2:
    render_kpi_card("Median Nightly Rate", f"${median_price:,.0f}", f"Mean ${mean_price:,.0f} / night")
with k3:
    render_kpi_card("Avg Guest Rating", f"{avg_rating:.2f} / 5" if has_rating else "n/a", "Across reviewed stays" if has_rating else "Not in this dataset")
with k4:
    render_kpi_card("Superhost Share", f"{superhost:.1f}%" if has_super else "n/a", "Top-tier hosts" if has_super else "Not in this dataset")

# Quick insights
sub_med = df.groupby("neighbourhood_cleansed")["price"].median()
sub_cnt = df["neighbourhood_cleansed"].value_counts()
st.markdown("<br>", unsafe_allow_html=True)
render_chips([
    ("Priciest suburb", f"{sub_med.idxmax()} (${sub_med.max():,.0f})"),
    ("Best-value suburb", f"{sub_med.idxmin()} (${sub_med.min():,.0f})"),
    ("Biggest supply", f"{sub_cnt.idxmax()} ({sub_cnt.max():,})"),
    ("Top room type", df["room_type"].mode().iloc[0]),
])

tab_price, tab_supply = st.tabs(["💰 Pricing", "🏘️ Supply & Quality"])

with tab_price:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        with st.container(border=True):
            top = (
                df.groupby("neighbourhood_cleansed", as_index=False)["price"].median()
                .sort_values("price").tail(10)
            )
            fig = px.bar(
                top, x="price", y="neighbourhood_cleansed", orientation="h",
                title="Median nightly price · top 10 suburbs (AUD)",
                labels={"price": "Median price ($)", "neighbourhood_cleansed": ""},
                color="price", color_continuous_scale=["#F6C98B", "#F2895F", "#B8442F"],
            )
            fig.update_traces(marker_cornerradius=6)
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(style_fig(fig, 420), use_container_width=True)
    with c2:
        with st.container(border=True):
            cap = (
                df[df["accommodates"].between(1, 12)]
                .groupby("accommodates", as_index=False)["price"].median()
            )
            fig = px.area(
                cap, x="accommodates", y="price", markers=True,
                title="Median price by guest capacity",
                labels={"accommodates": "Guests", "price": "Median price ($)"},
                color_discrete_sequence=[COASTAL_PALETTE[0]],
            )
            st.plotly_chart(style_fig(fig, 420), use_container_width=True)

    with st.container(border=True):
        p95 = df["price"].quantile(0.95)
        fig = px.histogram(
            df[df["price"] <= p95], x="price", nbins=36, marginal="box",
            title="Nightly rate distribution (up to the 95th percentile)",
            labels={"price": "Nightly rate ($)"},
            color_discrete_sequence=[COASTAL_PALETTE[1]],
        )
        fig.update_layout(bargap=0.06)
        st.plotly_chart(style_fig(fig, 400), use_container_width=True)

with tab_supply:
    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            rooms = df["room_type"].value_counts().reset_index()
            rooms.columns = ["room_type", "listings"]
            fig = px.pie(
                rooms, names="room_type", values="listings", hole=0.58,
                title="Inventory share by room type", color_discrete_sequence=COASTAL_PALETTE,
            )
            fig.update_traces(textposition="outside", textinfo="percent+label")
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, 400), use_container_width=True)
    with c4:
        with st.container(border=True):
            rated = df
            fig = px.box(
                rated[rated["price"] <= df["price"].quantile(0.95)],
                x="room_type", y="price", color="room_type",
                title="Price spread by room type",
                labels={"room_type": "", "price": "Nightly rate ($)"},
                color_discrete_sequence=COASTAL_PALETTE,
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, 400), use_container_width=True)

    with st.container(border=True):
      if not has_rating:
        st.info("Suburb rating vs. price needs a review rating column, which this dataset doesn't have.")
      else:
        sup = df.groupby("neighbourhood_cleansed").agg(
            listings=("price", "count"), rating=("review_scores_rating", "mean"), price=("price", "median")
        ).reset_index()
        sup = sup[sup["listings"] >= 5]
        fig = px.scatter(
            sup, x="rating", y="price", size="listings", color="price", hover_name="neighbourhood_cleansed",
            title="Suburb positioning · rating vs. median price (bubble = listings)",
            labels={"rating": "Avg rating", "price": "Median price ($)"},
            color_continuous_scale=["#7CC6B8", "#F6C98B", "#F2895F"], size_max=42,
        )
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig, 420), use_container_width=True)
