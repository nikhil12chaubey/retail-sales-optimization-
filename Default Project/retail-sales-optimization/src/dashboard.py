"""Streamlit dashboard for the retail analytics project.

Run from the project root:
    streamlit run src/dashboard.py
"""

from __future__ import annotations

import calendar
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import OUTPUT_DIR, PALETTE, PROCESSED_DIR, RAW_DIR  # noqa: E402


st.set_page_config(
    page_title="RetailPulse | Sales Patterns & Inventory",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #F6F7F9; }
    [data-testid="stSidebar"] { background: #12233F; }
    [data-testid="stSidebar"] * { color: #EAF0F6 !important; }
    [data-testid="stSidebar"] .stSelectbox label { color: #AFC1D6 !important; }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E4E8EF;
        border-radius: 16px;
        padding: 14px 16px 12px 16px;
        box-shadow: 0 2px 8px rgba(23, 35, 60, 0.04);
    }
    [data-testid="stMetricLabel"] { color: #667085; font-size: 0.78rem; font-weight: 600; letter-spacing: .02em; }
    [data-testid="stMetricValue"] { color: #17233C; font-size: 1.55rem; font-weight: 800; }
    [data-testid="stMetricDelta"] { font-size: 0.78rem; }
    .hero {
        background: linear-gradient(120deg, #12233F 0%, #1F3A5F 55%, #2E6F95 100%);
        color: white; border-radius: 22px; padding: 26px 30px; margin-bottom: 18px;
        box-shadow: 0 12px 30px rgba(18, 35, 63, 0.16);
    }
    .hero h1 { color: white; font-size: 2.05rem; margin: 0 0 6px 0; letter-spacing: -0.03em; }
    .hero p { color: #D6E4F0; margin: 0; font-size: 0.98rem; max-width: 900px; }
    .pill { display:inline-block; background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.2);
            color:#EAF0F6; padding:4px 10px; border-radius:999px; font-size:.72rem; margin-right:6px; margin-top:12px; }
    .section-title { color:#17233C; font-size:1.08rem; font-weight:800; margin: 8px 0 2px 0; }
    .section-sub { color:#667085; font-size:.84rem; margin-bottom: 8px; }
    .insight {
        background:#FFFFFF; border-left:4px solid #2A9D8F; border-radius:12px;
        padding:12px 16px; color:#344054; font-size:.9rem; box-shadow:0 2px 8px rgba(23,35,60,.04);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 10px 16px; font-weight: 600; }
    .stTabs [aria-selected="true"] { background: #FFFFFF; color: #1F3A5F; }
    div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid #E4E8EF; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> dict:
    products = pd.read_csv(RAW_DIR / "products.csv")
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    daily = pd.read_parquet(PROCESSED_DIR / "daily_sales.parquet")
    daily = daily.merge(products[["product_id", "product_name", "category"]], on="product_id", how="left")
    daily = daily.merge(stores[["store_id", "store_name", "region"]], on="store_id", how="left")
    daily["month_start"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    series = pd.read_csv(PROCESSED_DIR / "series_summary.csv")
    baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
    weekly = pd.read_parquet(PROCESSED_DIR / "weekly_sales.parquet")
    monthly = pd.read_csv(PROCESSED_DIR / "monthly_summary.csv", parse_dates=["month_start"])
    monthly = monthly[monthly["days_covered"] >= 20].copy()
    rules = pd.read_csv(OUTPUT_DIR / "association_rules.csv")
    affinity = pd.read_csv(OUTPUT_DIR / "category_affinity.csv")
    forecast = pd.read_csv(OUTPUT_DIR / "forecast_weekly.csv", parse_dates=["week_start"])
    metrics = pd.read_csv(OUTPUT_DIR / "forecast_metrics.csv")
    by_category = pd.read_csv(OUTPUT_DIR / "forecast_accuracy_by_category.csv")
    recommendations = pd.read_csv(OUTPUT_DIR / "inventory_recommendations.csv")
    comparison = pd.read_csv(OUTPUT_DIR / "inventory_policy_comparison.csv")
    kpis = {
        "base": json.loads((PROCESSED_DIR / "base_kpis.json").read_text(encoding="utf-8")),
        "pattern": json.loads((OUTPUT_DIR / "pattern_kpis.json").read_text(encoding="utf-8")),
        "forecast": json.loads((OUTPUT_DIR / "forecast_kpis.json").read_text(encoding="utf-8")),
        "inventory": json.loads((OUTPUT_DIR / "inventory_kpis.json").read_text(encoding="utf-8")),
    }
    return {
        "products": products,
        "stores": stores,
        "daily": daily,
        "series": series,
        "baskets": baskets,
        "weekly": weekly,
        "monthly": monthly,
        "rules": rules,
        "affinity": affinity,
        "forecast": forecast,
        "metrics": metrics,
        "by_category": by_category,
        "recommendations": recommendations,
        "comparison": comparison,
        "kpis": kpis,
    }


def money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.1f}k"
    return f"${value:,.0f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=45, b=10),
        title_font=dict(size=15, color=PALETTE["ink"]),
        font=dict(family="Inter, sans-serif", color=PALETTE["ink"], size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E8ECF2")
    return fig


def filter_daily(data: dict, store: str, category: str, abc: str) -> pd.DataFrame:
    df = data["daily"]
    if store != "All stores":
        df = df[df["store_name"] == store]
    if category != "All categories":
        df = df[df["category"] == category]
    if abc != "All ABC":
        abc_map = data["series"][["product_id", "abc_class"]].drop_duplicates()
        df = df.merge(abc_map, on="product_id", how="left")
        df = df[df["abc_class"] == abc]
    return df


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


DATA = load_data()
BASE = DATA["kpis"]["base"]
PATTERN = DATA["kpis"]["pattern"]
FORECAST = DATA["kpis"]["forecast"]
INVENTORY = DATA["kpis"]["inventory"]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛍️ RetailPulse")
    st.caption("Pattern mining · demand forecasting · inventory optimization")
    st.markdown("---")
    store_filter = st.selectbox("Store", ["All stores"] + sorted(DATA["stores"]["store_name"].tolist()))
    category_filter = st.selectbox(
        "Category", ["All categories"] + sorted(DATA["products"]["category"].unique().tolist())
    )
    abc_filter = st.selectbox("ABC class", ["All ABC", "A", "B", "C"])
    st.markdown("---")
    st.markdown("**Data window**")
    st.caption(f"{BASE['date_start']} → {BASE['date_end']}\n\n104 weeks · 8 stores · 45 SKUs")
    st.markdown("---")
    st.markdown("**Model**")
    st.caption("Global HistGradientBoosting (Poisson)\n\n12-week holdout · 8-week forward forecast")
    st.markdown("---")
    st.caption("Built with Python, pandas, scikit-learn, mlxtend, Plotly and Streamlit.")

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
        <h1>Retail Sales Pattern Mining & Inventory Optimization</h1>
        <p>An end-to-end decision-support project that finds cross-sell patterns, forecasts weekly
        SKU demand, and converts those forecasts into store-level reorder points, safety stock and
        order quantities.</p>
        <span class="pill">Market-basket analysis</span>
        <span class="pill">Demand forecasting</span>
        <span class="pill">Safety stock & EOQ</span>
        <span class="pill">52-week policy backtest</span>
    </div>
    """,
    unsafe_allow_html=True,
)

filtered_daily = filter_daily(DATA, store_filter, category_filter, abc_filter)
filtered_series = DATA["series"]
if store_filter != "All stores":
    filtered_series = filtered_series[filtered_series["store_name"] == store_filter]
if category_filter != "All categories":
    filtered_series = filtered_series[filtered_series["category"] == category_filter]
if abc_filter != "All ABC":
    filtered_series = filtered_series[filtered_series["abc_class"] == abc_filter]

filtered_revenue = filtered_daily["revenue"].sum()
filtered_margin = filtered_daily["gross_margin"].sum() / filtered_revenue if filtered_revenue else 0
filtered_units = filtered_daily["units"].sum()

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Revenue", money(filtered_revenue), f"{pct(filtered_margin)} gross margin")
k2.metric("Units sold", f"{filtered_units:,.0f}", f"{len(filtered_series):,.0f} active series")
k3.metric("Avg. basket", money(BASE["avg_basket_value"]), f"{BASE['multi_item_rate']:.0%} multi-item")
k4.metric("Forecast WAPE", pct(FORECAST["model_wape"]), f"{FORECAST['wape_improvement_vs_naive']:.0%} vs naive")
k5.metric("Inventory cost saving", money(INVENTORY["total_cost_saving"]), f"{INVENTORY['total_cost_saving_pct']:.0%} backtest")
k6.metric("Fill rate", pct(INVENTORY["optimized_fill_rate"]), f"{INVENTORY['fill_rate_gain_pp']:.1f} pp gain")

tabs = st.tabs(
    [
        "Executive overview",
        "Sales patterns",
        "Basket rules",
        "Demand forecast",
        "Inventory actions",
    ]
)

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with tabs[0]:
    left, right = st.columns([1.55, 1])
    with left:
        section("Revenue trajectory", "Monthly revenue and gross margin for the current filter")
        monthly = (
            filtered_daily.groupby("month_start", as_index=False)
            .agg(revenue=("revenue", "sum"), margin=("gross_margin", "sum"), units=("units", "sum"))
            .sort_values("month_start")
        )
        monthly["margin_pct"] = monthly["margin"] / monthly["revenue"]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=monthly["month_start"],
                y=monthly["revenue"],
                mode="lines+markers",
                name="Revenue",
                line=dict(color=PALETTE["navy"], width=3),
                fill="tozeroy",
                fillcolor="rgba(46,111,149,0.10)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=monthly["month_start"],
                y=monthly["margin_pct"],
                mode="lines",
                name="Gross margin %",
                yaxis="y2",
                line=dict(color=PALETTE["coral"], width=2, dash="dot"),
            )
        )
        fig.update_layout(
            yaxis=dict(title="Revenue", tickprefix="$", separatethousands=True),
            yaxis2=dict(title="Margin %", overlaying="y", side="right", tickformat=".0%", showgrid=False),
        )
        st.plotly_chart(style_fig(fig, 380), width='stretch', config={"displayModeBar": False})

    with right:
        section("Category mix", "Revenue share in the selected slice")
        cat = (
            filtered_daily.groupby("category", as_index=False)
            .agg(revenue=("revenue", "sum"), margin=("gross_margin", "sum"))
            .sort_values("revenue", ascending=False)
        )
        cat["share"] = cat["revenue"] / cat["revenue"].sum()
        fig = px.bar(
            cat.sort_values("revenue"),
            x="revenue",
            y="category",
            orientation="h",
            color="category",
            color_discrete_map={
                "Coffee & Tea": "#6F4E37",
                "Breakfast": "#E9C46A",
                "Snacks": "#E76F51",
                "Beverages": "#2A9D8F",
                "Pantry": "#8A5A44",
                "Personal Care": "#7B6D8D",
                "Household": "#2E6F95",
            },
            text=cat.sort_values("revenue")["share"].map(lambda x: f"{x:.0%}"),
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        fig.update_xaxes(tickprefix="$", separatethousands=True)
        st.plotly_chart(style_fig(fig, 380), width='stretch', config={"displayModeBar": False})

    c1, c2 = st.columns([1.15, 1])
    with c1:
        section("Store performance", "Revenue contribution and margin by store")
        store = (
            filtered_daily.groupby("store_name", as_index=False)
            .agg(revenue=("revenue", "sum"), margin=("gross_margin", "sum"))
            .sort_values("revenue")
        )
        store["margin_pct"] = store["margin"] / store["revenue"]
        fig = px.bar(
            store,
            x="revenue",
            y="store_name",
            orientation="h",
            color="margin_pct",
            color_continuous_scale=["#DCEAF2", "#2E6F95", "#1F3A5F"],
            text=store["margin_pct"].map(lambda x: f"{x:.0%}"),
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
        fig.update_xaxes(tickprefix="$", separatethousands=True)
        st.plotly_chart(style_fig(fig, 330), width='stretch', config={"displayModeBar": False})

    with c2:
        section("What the data says", "Three findings that drive the recommendations")
        top_rule = PATTERN.get("top_rule", "").replace("→", "→")
        st.markdown(
            f"""
            <div class="insight">
            <b>1. Baskets are highly structured.</b><br>
            {BASE['multi_item_rate']:.0%} of baskets contain more than one item. The strongest rule is
            <b>{top_rule}</b> with lift <b>{PATTERN['top_lift']:.2f}</b>.
            </div>
            <br>
            <div class="insight" style="border-left-color:#E9C46A;">
            <b>2. Demand is predictable enough to act on.</b><br>
            The global model achieves <b>{FORECAST['model_wape']:.1%} WAPE</b>, a
            <b>{FORECAST['wape_improvement_vs_naive']:.0%}</b> improvement over a seasonal-naive benchmark.
            </div>
            <br>
            <div class="insight" style="border-left-color:#E76F51;">
            <b>3. Inventory policy matters more than the forecast alone.</b><br>
            The backtest lifts fill rate from <b>{INVENTORY['current_fill_rate']:.1%}</b> to
            <b>{INVENTORY['optimized_fill_rate']:.1%}</b> while cutting annual inventory cost by
            <b>{INVENTORY['total_cost_saving_pct']:.0%}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Sales patterns
# ---------------------------------------------------------------------------
with tabs[1]:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        section("Day-of-week and seasonal rhythm", "Average daily revenue by weekday and month")
        heat = filtered_daily.copy()
        heat["day_name"] = heat["date"].dt.strftime("%a")
        heat["month"] = heat["date"].dt.month
        pivot = heat.pivot_table(index="day_name", columns="month", values="revenue", aggfunc="mean")
        pivot = pivot.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).reindex(
            columns=range(1, 13)
        )
        pivot.columns = [calendar.month_abbr[m] for m in pivot.columns]
        fig = px.imshow(
            pivot,
            text_auto=".2s",
            aspect="auto",
            color_continuous_scale="YlGnBu",
            labels=dict(x="", y="", color="Avg. revenue"),
        )
        fig.update_layout(coloraxis_colorbar=dict(title=""))
        st.plotly_chart(style_fig(fig, 360), width='stretch', config={"displayModeBar": False})

    with c2:
        section("Basket size", "Distribution of items per transaction")
        basket_slice = DATA["baskets"]
        if store_filter != "All stores":
            store_id = DATA["stores"].loc[DATA["stores"]["store_name"] == store_filter, "store_id"].iloc[0]
            basket_slice = basket_slice[basket_slice["store_id"] == store_id]
        sizes = basket_slice["items"].clip(upper=8).value_counts().sort_index()
        labels = [str(i) if i < 8 else "8+" for i in sizes.index]
        fig = px.bar(
            x=labels,
            y=sizes.values,
            color=sizes.values,
            color_continuous_scale=["#DCEAF2", "#2A9D8F"],
            labels=dict(x="Items per basket", y="Baskets"),
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_yaxes(tickformat=",")
        st.plotly_chart(style_fig(fig, 360), width='stretch', config={"displayModeBar": False})
        st.caption(
            f"Average basket: **{basket_slice['items'].mean():.2f} items** · "
            f"Multi-item rate: **{(basket_slice['items'] > 1).mean():.1%}**"
        )

    c1, c2 = st.columns([1, 1])
    with c1:
        section("Category seasonality", "Monthly revenue by category")
        season = (
            filtered_daily.groupby(["month_start", "category"], as_index=False)
            .agg(revenue=("revenue", "sum"))
            .sort_values("month_start")
        )
        fig = px.area(
            season,
            x="month_start",
            y="revenue",
            color="category",
            color_discrete_map={
                "Coffee & Tea": "#6F4E37",
                "Breakfast": "#E9C46A",
                "Snacks": "#E76F51",
                "Beverages": "#2A9D8F",
                "Pantry": "#8A5A44",
                "Personal Care": "#7B6D8D",
                "Household": "#2E6F95",
            },
        )
        fig.update_layout(yaxis_title="Revenue", xaxis_title="", legend_title="")
        fig.update_yaxes(tickprefix="$", separatethousands=True)
        st.plotly_chart(style_fig(fig, 340), width='stretch', config={"displayModeBar": False})

    with c2:
        section("Demand-pattern portfolio", "Store-SKU series classified by ADI and CV²")
        pattern = filtered_series.groupby(["demand_pattern", "abc_class"], as_index=False).size()
        fig = px.bar(
            pattern,
            x="demand_pattern",
            y="size",
            color="abc_class",
            barmode="stack",
            color_discrete_map={"A": "#2A9D8F", "B": "#E9C46A", "C": "#9AA4B2"},
            labels=dict(demand_pattern="", size="Series", abc_class="ABC"),
        )
        fig.update_layout(legend_title="ABC")
        st.plotly_chart(style_fig(fig, 340), width='stretch', config={"displayModeBar": False})
        st.caption(
            "ADI = average interval between non-zero demand weeks; CV² = squared coefficient of variation. "
            "Lumpy and intermittent series need different service-level and review policies."
        )

    section("Top products", "Ranked by revenue in the current filter")
    top = (
        filtered_daily.groupby(["product_name", "category"], as_index=False)
        .agg(revenue=("revenue", "sum"), units=("units", "sum"), margin=("gross_margin", "sum"))
        .sort_values("revenue", ascending=False)
        .head(15)
    )
    top["margin_pct"] = (top["margin"] / top["revenue"]) * 100
    st.dataframe(
        top,
        width='stretch',
        hide_index=True,
        column_config={
            "product_name": "Product",
            "category": "Category",
            "revenue": st.column_config.NumberColumn("Revenue", format="$%.0f"),
            "units": st.column_config.NumberColumn("Units", format="%.0f"),
            "margin": st.column_config.NumberColumn("Gross margin", format="$%.0f"),
            "margin_pct": st.column_config.NumberColumn("Margin %", format="%.1f%%"),
        },
    )

# ---------------------------------------------------------------------------
# Basket rules
# ---------------------------------------------------------------------------
with tabs[2]:
    section("Cross-sell rules", "FP-Growth frequent itemsets converted into association rules")
    f1, f2, f3 = st.columns([1, 1, 1.2])
    min_lift = f1.slider("Minimum lift", 1.0, float(max(2.0, DATA["rules"]["lift"].max())), 1.5, 0.1)
    min_conf = f2.slider("Minimum confidence", 0.0, 0.8, 0.25, 0.05)
    search = f3.text_input("Search a product", "")
    rules = DATA["rules"].copy()
    rules = rules[(rules["lift"] >= min_lift) & (rules["confidence"] >= min_conf)]
    if search:
        mask = rules["rule"].str.contains(search, case=False, na=False)
        rules = rules[mask]
    rules = rules.sort_values(["lift", "confidence"], ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rules in view", f"{len(rules):,}")
    c2.metric("Baskets analysed", f"{PATTERN['baskets_analyzed']:,}")
    c3.metric("Frequent itemsets", f"{PATTERN['frequent_itemsets']:,}")

    if rules.empty:
        st.info("No rules match the current filters. Try lowering lift or confidence.")
    else:
        c1, c2 = st.columns([1.25, 1])
        with c1:
            top_rules = rules.head(14).sort_values("lift")
            fig = px.bar(
                top_rules,
                x="lift",
                y="rule",
                orientation="h",
                color="confidence",
                color_continuous_scale=["#F6D5B8", "#E76F51", "#B23A2B"],
                labels=dict(lift="Lift", rule="", confidence="Confidence"),
                hover_data=["support", "confidence"],
            )
            fig.update_layout(coloraxis_colorbar=dict(title="Conf."))
            st.plotly_chart(style_fig(fig, 440), width='stretch', config={"displayModeBar": False})

        with c2:
            fig = px.scatter(
                rules,
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                hover_name="rule",
                color_continuous_scale="Teal",
                labels=dict(support="Support", confidence="Confidence", lift="Lift"),
            )
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(style_fig(fig, 440), width='stretch', config={"displayModeBar": False})

    c1, c2 = st.columns([1.1, 1])
    with c1:
        section("Rule detail", "Sorted by lift; confidence is P(consequent | antecedent)")
        show = rules.head(25).copy()
        show["support"] = show["support"].map(lambda x: f"{x:.1%}")
        show["confidence"] = show["confidence"].map(lambda x: f"{x:.1%}")
        show["lift"] = show["lift"].map(lambda x: f"{x:.2f}")
        st.dataframe(
            show[["rule", "support", "confidence", "lift"]],
            width='stretch',
            hide_index=True,
            column_config={"rule": "Rule"},
        )
    with c2:
        section("Category affinity", "Lift between categories (diagonal removed)")
        pivot = DATA["affinity"].pivot(index="category_a", columns="category_b", values="lift")
        pivot = pivot.mask(np.eye(len(pivot), dtype=bool))
        order = pivot.mean(axis=0).sort_values(ascending=False).index
        pivot = pivot.loc[order, order]
        fig = px.imshow(
            pivot,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=0.7,
            zmax=1.5,
            aspect="auto",
            labels=dict(x="", y="", color="Lift"),
        )
        fig.update_layout(coloraxis_colorbar=dict(title=""))
        st.plotly_chart(style_fig(fig, 380), width='stretch', config={"displayModeBar": False})

    st.markdown(
        f"""
        <div class="insight">
        <b>How to use this:</b> promote the antecedent and place the consequent nearby (or bundle them).
        The strongest current rule is <b>{PATTERN.get('top_rule', '').replace('→', '→')}</b> with
        <b>{PATTERN.get('top_lift', 0):.2f}× lift</b> and
        <b>{PATTERN.get('top_rule_confidence', 0):.0%} confidence</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------
with tabs[3]:
    section("Demand forecast", "Holdout performance and the next 8 weeks at store-SKU level")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model WAPE", pct(FORECAST["model_wape"]), f"{FORECAST['wape_improvement_vs_naive']:.0%} vs naive", delta_color="inverse")
    c2.metric("MAE", f"{FORECAST['model_mae']:.2f} units", f"RMSE {FORECAST['model_rmse']:.2f}")
    c3.metric("Forecast units", f"{FORECAST['forecast_units_next_8_weeks']:,.0f}", "next 8 weeks")
    c4.metric("Forecast revenue", money(FORECAST["forecast_revenue_next_8_weeks"]), "at planned prices")

    series_options = filtered_series.sort_values("total_revenue", ascending=False)
    if series_options.empty:
        st.warning("No series match the current filters.")
    else:
        c1, c2 = st.columns([1, 1])
        store_names = series_options["store_name"].drop_duplicates().tolist()
        store_choice = c1.selectbox("Store for forecast detail", store_names, key="fc_store")
        products_in_store = series_options[series_options["store_name"] == store_choice]
        product_choice = c2.selectbox(
            "Product", products_in_store["product_name"].tolist(), key="fc_product"
        )
        chosen = products_in_store[products_in_store["product_name"] == product_choice].iloc[0]
        key = (chosen["store_id"], chosen["product_id"])
        fc = DATA["forecast"][
            (DATA["forecast"]["store_id"] == key[0]) & (DATA["forecast"]["product_id"] == key[1])
        ].sort_values("week_start")
        hist = DATA["weekly"][
            (DATA["weekly"]["store_id"] == key[0]) & (DATA["weekly"]["product_id"] == key[1])
        ].sort_values("week_start")
        if not fc.empty:
            first = fc["week_start"].min()
            hist = hist[hist["week_start"] >= first - pd.Timedelta(weeks=18)]
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=hist["week_start"],
                    y=hist["units"],
                    mode="lines+markers",
                    name="Actual",
                    line=dict(color=PALETTE["navy"], width=2.4),
                )
            )
            test = fc[~fc["is_future"]]
            future = fc[fc["is_future"]]
            fig.add_trace(
                go.Scatter(
                    x=test["week_start"],
                    y=test["forecast_units"],
                    mode="lines+markers",
                    name="Holdout forecast",
                    line=dict(color=PALETTE["coral"], width=2),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([test["week_start"], test["week_start"].iloc[::-1]]),
                    y=pd.concat([test["upper_80"], test["lower_80"].iloc[::-1]]),
                    fill="toself",
                    fillcolor="rgba(231,111,81,0.12)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=future["week_start"],
                    y=future["forecast_units"],
                    mode="lines+markers",
                    name="8-week forecast",
                    line=dict(color=PALETTE["teal"], width=2.8),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([future["week_start"], future["week_start"].iloc[::-1]]),
                    y=pd.concat([future["upper_80"], future["lower_80"].iloc[::-1]]),
                    fill="toself",
                    fillcolor="rgba(42,157,143,0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="80% interval",
                )
            )
            if not future.empty:
                fig.add_vline(x=future["week_start"].min(), line_dash="dot", line_color="#98A2B3")
            fig.update_layout(
                title=f"{chosen['product_name']} · {chosen['store_name']}",
                yaxis_title="Weekly units",
                xaxis_title="",
            )
            st.plotly_chart(style_fig(fig, 430), width='stretch', config={"displayModeBar": False})

    c1, c2 = st.columns([1, 1])
    with c1:
        section("Model comparison", "12-week holdout WAPE")
        fig = px.bar(
            DATA["metrics"],
            x="wape",
            y="model",
            orientation="h",
            color="model",
            color_discrete_sequence=["#2A9D8F", "#98A2B3", "#E9C46A"],
            text=DATA["metrics"]["wape"].map(lambda x: f"{x:.1%}"),
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="WAPE (lower is better)", yaxis_title="")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style_fig(fig, 300), width='stretch', config={"displayModeBar": False})
    with c2:
        section("Chain-level outlook", "Sum of the next 8 weekly forecasts")
        fut = DATA["forecast"][DATA["forecast"]["is_future"]]
        total = (
            fut.groupby("week_start", as_index=False)
            .agg(forecast=("forecast_units", "sum"), lower=("lower_80", "sum"), upper=("upper_80", "sum"))
            .sort_values("week_start")
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=total["week_start"],
                y=total["forecast"],
                mode="lines+markers",
                name="Forecast",
                line=dict(color=PALETTE["teal"], width=2.8),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([total["week_start"], total["week_start"].iloc[::-1]]),
                y=pd.concat([total["upper"], total["lower"].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(42,157,143,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.update_layout(yaxis_title="Units", xaxis_title="")
        st.plotly_chart(style_fig(fig, 300), width='stretch', config={"displayModeBar": False})

    section("Accuracy by category", "The model is strongest in high-volume, stable categories")
    acc = DATA["by_category"].copy()
    for col in ["model_wape", "seasonal_naive_wape", "moving_average_wape"]:
        acc[col] = acc[col] * 100
    st.dataframe(
        acc,
        width='stretch',
        hide_index=True,
        column_config={
            "category": "Category",
            "n": "Observations",
            "model_wape": st.column_config.NumberColumn("Model WAPE", format="%.1f%%"),
            "seasonal_naive_wape": st.column_config.NumberColumn("Seasonal naive", format="%.1f%%"),
            "moving_average_wape": st.column_config.NumberColumn("Moving average", format="%.1f%%"),
        },
    )

# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------
with tabs[4]:
    section("Inventory recommendations", "Forward-looking (R, Q) policy using the 8-week forecast")
    rec = DATA["recommendations"].copy()
    if store_filter != "All stores":
        rec = rec[rec["store_name"] == store_filter]
    if category_filter != "All categories":
        rec = rec[rec["category"] == category_filter]
    if abc_filter != "All ABC":
        rec = rec[rec["abc_class"] == abc_filter]
    action_options = ["All actions"] + sorted(rec["action"].unique().tolist())
    action_filter = st.selectbox("Action filter", action_options, key="inv_action")
    if action_filter != "All actions":
        rec = rec[rec["action"] == action_filter]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Order now", f"{(rec['action'] == 'Order now').sum():,}", money(rec.loc[rec['action'] == 'Order now', 'recommended_order_value'].sum()))
    c2.metric("Overstock", f"{(rec['action'] == 'Overstock').sum():,}", money(rec["excess_value"].sum()))
    c3.metric("Healthy", f"{(rec['action'] == 'Healthy').sum():,}", "within policy")
    c4.metric("Order value", money(rec["recommended_order_value"].sum()), f"{rec['recommended_order_qty'].sum():,.0f} units")
    c5.metric("Avg. days supply", f"{rec['days_of_supply'].replace(999, np.nan).mean():.1f}", "on hand")

    c1, c2 = st.columns([1.15, 1])
    with c1:
        section("Action map", "Days of supply vs stockout risk")
        plot = rec.copy()
        plot["days_of_supply_plot"] = plot["days_of_supply"].clip(upper=60)
        fig = px.scatter(
            plot,
            x="days_of_supply_plot",
            y="stockout_risk",
            color="action",
            size="inventory_value",
            hover_name="product_name",
            hover_data=["store_name", "abc_class", "recommended_order_qty"],
            color_discrete_map={
                "Order now": "#E76F51",
                "Watch": "#E9C46A",
                "Overstock": "#2E6F95",
                "Healthy": "#2A9D8F",
            },
            labels=dict(days_of_supply_plot="Days of supply", stockout_risk="Stockout risk", action="Action"),
        )
        fig.add_vline(x=45, line_dash="dash", line_color="#98A2B3")
        fig.add_hline(y=0.25, line_dash="dot", line_color="#98A2B3")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style_fig(fig, 390), width='stretch', config={"displayModeBar": False})

    with c2:
        section("Policy backtest", "Same realised demand, two policies")
        comp = DATA["comparison"].copy()
        fig = go.Figure()
        for component, color in [
            ("holding_cost", "#2A9D8F"),
            ("ordering_cost", "#E9C46A"),
            ("stockout_cost", "#E76F51"),
        ]:
            fig.add_trace(
                go.Bar(
                    x=comp["policy"]
                    .str.replace("Current (10-day ROP, 28-day cover)", "Current", regex=False)
                    .str.replace("Recommended (lead-time ROP + safety stock)", "Recommended", regex=False),
                    y=comp[component],
                    name=component.replace("_", " ").title(),
                    marker_color=color,
                )
            )
        fig.update_layout(barmode="stack", yaxis_title="Annual cost", xaxis_title="")
        fig.update_yaxes(tickprefix="$", separatethousands=True)
        st.plotly_chart(style_fig(fig, 390), width='stretch', config={"displayModeBar": False})
        st.caption(
            f"Fill rate **{INVENTORY['current_fill_rate']:.1%} → {INVENTORY['optimized_fill_rate']:.1%}** · "
            f"Annual cost **{money(INVENTORY['current_total_cost'])} → {money(INVENTORY['optimized_total_cost'])}** · "
            f"Savings **{INVENTORY['total_cost_saving_pct']:.0%}**"
        )

    section("Order recommendations", "Filtered action list; download for store operations")
    display = rec[
        [
            "store_name",
            "product_name",
            "category",
            "abc_class",
            "demand_pattern",
            "action",
            "on_hand_units",
            "days_of_supply",
            "reorder_point",
            "order_up_to",
            "recommended_order_qty",
            "recommended_order_value",
            "stockout_risk",
        ]
    ].copy()
    display["stockout_risk"] = display["stockout_risk"].map(lambda x: f"{x:.0%}")
    st.dataframe(
        display,
        width='stretch',
        hide_index=True,
        height=420,
        column_config={
            "store_name": "Store",
            "product_name": "Product",
            "category": "Category",
            "abc_class": "ABC",
            "demand_pattern": "Demand pattern",
            "action": "Action",
            "on_hand_units": st.column_config.NumberColumn("On hand", format="%.0f"),
            "days_of_supply": st.column_config.NumberColumn("Days supply", format="%.1f"),
            "reorder_point": st.column_config.NumberColumn("ROP", format="%.1f"),
            "order_up_to": st.column_config.NumberColumn("Order-up-to", format="%.1f"),
            "recommended_order_qty": st.column_config.NumberColumn("Order qty", format="%.0f"),
            "recommended_order_value": st.column_config.NumberColumn("Order value", format="$%.2f"),
            "stockout_risk": "Stockout risk",
        },
    )
    st.download_button(
        "Download recommendations (CSV)",
        rec.to_csv(index=False).encode("utf-8"),
        "inventory_recommendations.csv",
        "text/csv",
        width='content',
    )

    st.markdown(
        f"""
        <div class="insight">
        <b>Policy logic:</b> reorder point = expected lead-time demand + z × σ × √lead time.
        Safety stock is set by ABC class (A 97.5%, B 95%, C 90%).
        Order quantity is EOQ, capped by shelf life and a 45-day practical ceiling.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.caption(
    "RetailPulse · Synthetic 104-week retail dataset · Forecasts and inventory results are generated by "
    "`python -m src.run_pipeline`. This dashboard is a decision-support prototype, not a production system."
)
