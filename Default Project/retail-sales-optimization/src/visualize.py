"""Report-ready static charts.

The Streamlit dashboard uses interactive Plotly charts; these PNGs are for the
notebook, README and written report so the project looks consistent everywhere.
"""

from __future__ import annotations

import calendar
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

try:
    from .config import CATEGORY_COLORS, FIGURE_DIR, OUTPUT_DIR, PALETTE, PROCESSED_DIR
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # noqa: E402
        CATEGORY_COLORS,
        FIGURE_DIR,
        OUTPUT_DIR,
        PALETTE,
        PROCESSED_DIR,
    )


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#D8DEE9",
        "axes.grid": True,
        "grid.color": "#E8ECF2",
        "grid.linewidth": 0.8,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
        "figure.dpi": 120,
    }
)


def _save(fig: plt.Figure, name: str) -> Path:
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _currency(x: float, _pos=None) -> str:
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:.0f}k"
    return f"${x:.0f}"


def _monthly_revenue(monthly: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(monthly["month_start"], monthly["revenue"], color=PALETTE["navy"], lw=2.4, marker="o", ms=3)
    ax.fill_between(monthly["month_start"], monthly["revenue"], color=PALETTE["blue"], alpha=0.12)
    ax.set_title("Monthly revenue and gross margin", loc="left")
    ax.set_ylabel("Revenue")
    ax.yaxis.set_major_formatter(FuncFormatter(_currency))
    ax.set_xlabel("")
    ax2 = ax.twinx()
    ax2.plot(
        monthly["month_start"],
        monthly["margin_pct"] * 100,
        color=PALETTE["coral"],
        lw=1.8,
        linestyle="--",
        label="Gross margin %",
    )
    ax2.set_ylabel("Gross margin %")
    ax2.set_ylim(45, 62)
    ax2.grid(False)
    # Holiday shading.
    for year in sorted(monthly["month_start"].dt.year.unique()):
        start = pd.Timestamp(year=year, month=11, day=15)
        end = pd.Timestamp(year=year, month=12, day=31)
        ax.axvspan(start, end, color=PALETTE["gold"], alpha=0.10, lw=0)
    ax.text(
        0.01,
        0.95,
        "Holiday season shaded",
        transform=ax.transAxes,
        fontsize=8,
        color=PALETTE["muted"],
        va="top",
    )
    fig.autofmt_xdate(rotation=0)
    _save(fig, "01_monthly_revenue.png")


def _sales_heatmap(daily_business: pd.DataFrame) -> None:
    day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    month_order = [calendar.month_abbr[i] for i in range(1, 13)]
    pivot = (
        daily_business.pivot_table(index="day_name", columns="month", values="revenue", aggfunc="mean")
        .reindex(day_order)
        .reindex(columns=range(1, 13))
    )
    pivot.columns = month_order
    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title("Average daily revenue by day of week and month", loc="left")
    ax.grid(False)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            if not np.isnan(value):
                ax.text(
                    j,
                    i,
                    f"{value / 1000:.1f}k",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if value > np.nanpercentile(pivot, 65) else PALETTE["ink"],
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Avg. daily revenue")
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(_currency))
    _save(fig, "02_sales_heatmap.png")


def _category_mix(product_summary: pd.DataFrame) -> None:
    cat = (
        product_summary.groupby("category", as_index=False)
        .agg(revenue=("revenue", "sum"), margin=("margin", "sum"))
        .sort_values("revenue")
    )
    cat["margin_pct"] = cat["margin"] / cat["revenue"]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    colors = [CATEGORY_COLORS.get(c, PALETTE["blue"]) for c in cat["category"]]
    bars = ax.barh(cat["category"], cat["revenue"], color=colors, height=0.65)
    ax.set_title("Revenue and margin contribution by category", loc="left")
    ax.set_xlabel("Revenue")
    ax.xaxis.set_major_formatter(FuncFormatter(_currency))
    for bar, margin in zip(bars, cat["margin_pct"]):
        ax.text(
            bar.get_width() + cat["revenue"].max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{margin:.1%} margin",
            va="center",
            fontsize=8.5,
            color=PALETTE["muted"],
        )
    ax.set_xlim(0, cat["revenue"].max() * 1.22)
    _save(fig, "03_category_mix.png")


def _basket_size(baskets: pd.DataFrame) -> None:
    sizes = baskets["items"].clip(upper=8).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    labels = [str(i) if i < 8 else "8+" for i in sizes.index]
    bars = ax.bar(labels, sizes.values, color=PALETTE["teal"], width=0.65)
    for bar, value in zip(bars, sizes.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + sizes.max() * 0.01,
            f"{value / len(baskets):.0%}",
            ha="center",
            fontsize=8.5,
            color=PALETTE["muted"],
        )
    ax.set_title("Basket size distribution", loc="left")
    ax.set_xlabel("Items per basket")
    ax.set_ylabel("Number of baskets")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.text(
        0.99,
        0.95,
        f"Average basket: {baskets['items'].mean():.2f} items\n"
        f"Multi-item rate: {(baskets['items'] > 1).mean():.1%}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["sand"], edgecolor="none"),
    )
    _save(fig, "04_basket_size.png")


def _top_rules(rules: pd.DataFrame) -> None:
    if rules.empty:
        return
    top = rules.sort_values(["lift", "confidence"], ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.barh(top["rule"], top["lift"], color=PALETTE["coral"], height=0.62)
    for bar, conf in zip(bars, top["confidence"]):
        ax.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{conf:.0%} conf.",
            va="center",
            fontsize=8.5,
            color=PALETTE["muted"],
        )
    ax.set_title("Top association rules by lift", loc="left")
    ax.set_xlabel("Lift (times more likely than random)")
    ax.set_xlim(0, top["lift"].max() * 1.18)
    ax.tick_params(axis="y", labelsize=8.2)
    _save(fig, "05_top_rules.png")


def _rule_scatter(rules: pd.DataFrame) -> None:
    if rules.empty:
        return
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    sizes = 20 + (rules["lift"] - rules["lift"].min()) / max(rules["lift"].max() - rules["lift"].min(), 1) * 220
    scatter = ax.scatter(
        rules["support"],
        rules["confidence"],
        s=sizes,
        c=rules["lift"],
        cmap="viridis",
        alpha=0.72,
        edgecolor="white",
        linewidth=0.5,
    )
    for _, row in rules.head(6).iterrows():
        ax.annotate(
            row["rule"],
            (row["support"], row["confidence"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=7.2,
            color=PALETTE["ink"],
        )
    ax.set_title("Rule support vs confidence (bubble size = lift)", loc="left")
    ax.set_xlabel("Support (share of baskets)")
    ax.set_ylabel("Confidence")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    cbar = fig.colorbar(scatter, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Lift")
    _save(fig, "06_rule_scatter.png")


def _category_affinity(affinity: pd.DataFrame) -> None:
    pivot = affinity.pivot(index="category_a", columns="category_b", values="lift")
    pivot = pivot.mask(np.eye(len(pivot), dtype=bool))
    order = pivot.mean(axis=0).sort_values(ascending=False).index
    pivot = pivot.loc[order, order]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    im = ax.imshow(pivot.to_numpy(), cmap="RdBu_r", vmin=0.7, vmax=1.5)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title("Cross-category lift (diagonal removed)", loc="left")
    ax.grid(False)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            if not np.isnan(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value > 1.3 or value < 0.8 else PALETTE["ink"],
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Lift")
    _save(fig, "07_category_affinity.png")


def _forecast_example(series: pd.DataFrame, weekly: pd.DataFrame, forecast: pd.DataFrame) -> None:
    top = series.sort_values("total_revenue", ascending=False).iloc[0]
    key = (top["store_id"], top["product_id"])
    hist = weekly[(weekly["store_id"] == key[0]) & (weekly["product_id"] == key[1])].sort_values("week_start")
    fc = forecast[(forecast["store_id"] == key[0]) & (forecast["product_id"] == key[1])].sort_values("week_start")
    if fc.empty:
        return
    first_forecast = fc["week_start"].min()
    hist = hist[hist["week_start"] >= first_forecast - pd.Timedelta(weeks=20)]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.plot(hist["week_start"], hist["units"], color=PALETTE["navy"], lw=2, marker="o", ms=3, label="Actual")
    test = fc[~fc["is_future"]]
    future = fc[fc["is_future"]]
    if not test.empty:
        ax.plot(
            test["week_start"],
            test["forecast_units"],
            color=PALETTE["coral"],
            lw=2,
            marker="o",
            ms=3,
            label="Holdout forecast",
        )
        ax.fill_between(
            test["week_start"],
            test["lower_80"],
            test["upper_80"],
            color=PALETTE["coral"],
            alpha=0.12,
            label="80% interval",
        )
    if not future.empty:
        ax.plot(
            future["week_start"],
            future["forecast_units"],
            color=PALETTE["teal"],
            lw=2.4,
            marker="o",
            ms=3,
            label="8-week forecast",
        )
        ax.fill_between(
            future["week_start"],
            future["lower_80"],
            future["upper_80"],
            color=PALETTE["teal"],
            alpha=0.15,
        )
    ax.axvline(future["week_start"].min() if not future.empty else first_forecast, color=PALETTE["muted"], ls=":", lw=1)
    ax.set_title(f"Demand forecast: {top['product_name']} at {top['store_name']}", loc="left")
    ax.set_ylabel("Weekly units")
    ax.legend(loc="upper left", frameon=False, ncol=4)
    fig.autofmt_xdate(rotation=0)
    _save(fig, "08_forecast_example.png")


def _forecast_accuracy(metrics: pd.DataFrame, by_category: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.35]})
    colors = [PALETTE["teal"], PALETTE["muted"], PALETTE["gold"]]
    bars = axes[0].bar(metrics["model"], metrics["wape"], color=colors[: len(metrics)])
    axes[0].set_title("Forecast error by model", loc="left")
    axes[0].set_ylabel("WAPE (lower is better)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    axes[0].tick_params(axis="x", rotation=15)
    for bar, value in zip(bars, metrics["wape"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.1%}",
            ha="center",
            fontsize=9,
            color=PALETTE["ink"],
        )

    cat = by_category.sort_values("model_wape", ascending=True)
    y = np.arange(len(cat))
    axes[1].barh(y - 0.18, cat["seasonal_naive_wape"], height=0.34, color=PALETTE["muted"], alpha=0.55, label="Seasonal naive")
    axes[1].barh(y + 0.18, cat["model_wape"], height=0.34, color=PALETTE["teal"], label="Gradient boosting")
    axes[1].set_yticks(y, cat["category"])
    axes[1].set_title("WAPE by category", loc="left")
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    _save(fig, "09_forecast_accuracy.png")


def _abc_pareto(product_summary: pd.DataFrame) -> None:
    df = product_summary.sort_values("revenue", ascending=False).reset_index(drop=True)
    df["cum_share"] = df["revenue"].cumsum() / df["revenue"].sum()
    colors = {"A": PALETTE["teal"], "B": PALETTE["gold"], "C": PALETTE["muted"]}
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.bar(range(len(df)), df["revenue"], color=[colors[c] for c in df["abc_class"]], width=0.75)
    ax.set_ylabel("Revenue")
    ax.yaxis.set_major_formatter(FuncFormatter(_currency))
    ax.set_title("ABC analysis: a small set of SKUs drives most revenue", loc="left")
    ax.set_xticks(range(len(df)))
    labels = [name if i < 12 else "" for i, name in enumerate(df["product_name"])]
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.2)
    ax2 = ax.twinx()
    ax2.plot(range(len(df)), df["cum_share"], color=PALETTE["navy"], lw=2)
    ax2.axhline(0.70, color=PALETTE["coral"], ls="--", lw=1)
    ax2.axhline(0.90, color=PALETTE["orange"], ls="--", lw=1)
    ax2.set_ylabel("Cumulative revenue share")
    ax2.set_ylim(0, 1.02)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax2.grid(False)
    for label, color in [("A: 70%", PALETTE["coral"]), ("B: 90%", PALETTE["orange"])]:
        ax2.text(len(df) * 0.99, float(label.split(":")[1].strip("%")) / 100 + 0.015, label, ha="right", fontsize=8, color=color)
    _save(fig, "10_abc_pareto.png")


def _inventory_comparison(comparison: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.25, 1]})
    labels = ["Current", "Recommended"]
    holding = comparison["holding_cost"].to_numpy()
    ordering = comparison["ordering_cost"].to_numpy()
    stockout = comparison["stockout_cost"].to_numpy()
    x = np.arange(2)
    axes[0].bar(x, holding, color=PALETTE["teal"], label="Holding", width=0.55)
    axes[0].bar(x, ordering, bottom=holding, color=PALETTE["gold"], label="Ordering", width=0.55)
    axes[0].bar(x, stockout, bottom=holding + ordering, color=PALETTE["coral"], label="Stockout", width=0.55)
    axes[0].set_xticks(x, labels)
    axes[0].set_title("Annual inventory cost (52-week backtest)", loc="left")
    axes[0].yaxis.set_major_formatter(FuncFormatter(_currency))
    axes[0].legend(frameon=False, loc="upper right")
    for i, total in enumerate(holding + ordering + stockout):
        axes[0].text(i, total * 1.01, _currency(total), ha="center", fontsize=9, color=PALETTE["ink"])

    bars = axes[1].bar(labels, comparison["avg_inventory_value"], color=[PALETTE["muted"], PALETTE["teal"]], width=0.5)
    axes[1].set_title("Average inventory value", loc="left")
    axes[1].yaxis.set_major_formatter(FuncFormatter(_currency))
    for bar, fill in zip(bars, comparison["fill_rate"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"{_currency(bar.get_height())}\n{fill:.1%} fill",
            ha="center",
            fontsize=8.5,
            color=PALETTE["ink"],
        )
    axes[1].set_ylim(0, comparison["avg_inventory_value"].max() * 1.28)
    fig.tight_layout()
    _save(fig, "11_inventory_comparison.png")


def _inventory_actions(recommendations: pd.DataFrame) -> None:
    df = recommendations.copy()
    df["days_of_supply_plot"] = df["days_of_supply"].clip(upper=60)
    colors = {
        "Order now": PALETTE["coral"],
        "Watch": PALETTE["gold"],
        "Overstock": PALETTE["blue"],
        "Healthy": PALETTE["teal"],
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for action, group in df.groupby("action"):
        ax.scatter(
            group["days_of_supply_plot"],
            group["stockout_risk"],
            s=18 + group["inventory_value"].clip(upper=500) * 0.8,
            color=colors.get(action, PALETTE["muted"]),
            alpha=0.72,
            edgecolor="white",
            linewidth=0.4,
            label=action,
        )
    ax.axvline(45, color=PALETTE["muted"], ls="--", lw=1)
    ax.axhline(0.25, color=PALETTE["muted"], ls=":", lw=1)
    ax.set_xlabel("Days of supply (capped at 60)")
    ax.set_ylabel("Estimated stockout risk")
    ax.set_title("Inventory action map", loc="left")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.legend(frameon=False, loc="upper right", ncol=2)
    _save(fig, "12_inventory_actions.png")


def _demand_patterns(series: pd.DataFrame) -> None:
    pivot = pd.crosstab(series["demand_pattern"], series["abc_class"])
    order = [c for c in ["Smooth", "Erratic", "Intermittent", "Lumpy"] if c in pivot.index]
    pivot = pivot.reindex(order)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bottom = np.zeros(len(pivot))
    colors = {"A": PALETTE["teal"], "B": PALETTE["gold"], "C": PALETTE["muted"]}
    for abc in ["A", "B", "C"]:
        if abc not in pivot.columns:
            continue
        values = pivot[abc].to_numpy()
        ax.bar(pivot.index, values, bottom=bottom, color=colors[abc], label=f"ABC {abc}", width=0.62)
        bottom += values
    ax.set_title("Demand-pattern classification of store-SKU series", loc="left")
    ax.set_ylabel("Number of series")
    ax.legend(frameon=False, loc="upper right")
    for i, total in enumerate(bottom):
        ax.text(i, total + 3, f"{int(total)}", ha="center", fontsize=9, color=PALETTE["ink"])
    _save(fig, "13_demand_patterns.png")


def _store_performance(store_summary: pd.DataFrame) -> None:
    df = store_summary.sort_values("revenue", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    bars = ax.barh(df["store_name"], df["revenue"], color=PALETTE["blue"], height=0.62)
    ax.set_title("Store revenue contribution", loc="left")
    ax.set_xlabel("Revenue")
    ax.xaxis.set_major_formatter(FuncFormatter(_currency))
    for bar, margin in zip(bars, df["margin_pct"]):
        ax.text(
            bar.get_width() + df["revenue"].max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{margin:.1%}",
            va="center",
            fontsize=8.5,
            color=PALETTE["muted"],
        )
    ax.set_xlim(0, df["revenue"].max() * 1.15)
    _save(fig, "14_store_performance.png")


def _future_total(forecast: pd.DataFrame) -> None:
    future = forecast[forecast["is_future"]].copy()
    if future.empty:
        return
    total = (
        future.groupby("week_start", as_index=False)
        .agg(forecast=("forecast_units", "sum"), lower=("lower_80", "sum"), upper=("upper_80", "sum"))
        .sort_values("week_start")
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(total["week_start"], total["forecast"], color=PALETTE["teal"], lw=2.5, marker="o", ms=4)
    ax.fill_between(total["week_start"], total["lower"], total["upper"], color=PALETTE["teal"], alpha=0.16)
    ax.set_title("Chain-level demand forecast, next 8 weeks", loc="left")
    ax.set_ylabel("Units")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    fig.autofmt_xdate(rotation=0)
    _save(fig, "15_future_total.png")


def run_visualizations() -> list[Path]:
    monthly = pd.read_csv(PROCESSED_DIR / "monthly_summary.csv", parse_dates=["month_start"])
    monthly = monthly[monthly["days_covered"] >= 20].copy()
    daily_business = pd.read_csv(PROCESSED_DIR / "daily_business_summary.csv", parse_dates=["date"])
    product_summary = pd.read_csv(PROCESSED_DIR / "product_summary.csv")
    series = pd.read_csv(PROCESSED_DIR / "series_summary.csv")
    baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
    weekly = pd.read_parquet(PROCESSED_DIR / "weekly_sales.parquet")
    rules = pd.read_csv(OUTPUT_DIR / "association_rules.csv")
    affinity = pd.read_csv(OUTPUT_DIR / "category_affinity.csv")
    metrics = pd.read_csv(OUTPUT_DIR / "forecast_metrics.csv")
    by_category = pd.read_csv(OUTPUT_DIR / "forecast_accuracy_by_category.csv")
    forecast = pd.read_csv(OUTPUT_DIR / "forecast_weekly.csv", parse_dates=["week_start"])
    comparison = pd.read_csv(OUTPUT_DIR / "inventory_policy_comparison.csv")
    recommendations = pd.read_csv(OUTPUT_DIR / "inventory_recommendations.csv")
    store_summary = pd.read_csv(PROCESSED_DIR / "store_summary.csv")

    _monthly_revenue(monthly)
    _sales_heatmap(daily_business)
    _category_mix(product_summary)
    _basket_size(baskets)
    _top_rules(rules)
    _rule_scatter(rules)
    _category_affinity(affinity)
    _forecast_example(series, weekly, forecast)
    _forecast_accuracy(metrics, by_category)
    _abc_pareto(product_summary)
    _inventory_comparison(comparison)
    _inventory_actions(recommendations)
    _demand_patterns(series)
    _store_performance(store_summary)
    _future_total(forecast)

    paths = sorted(FIGURE_DIR.glob("*.png"))
    print(f"Saved {len(paths)} charts to {FIGURE_DIR}")
    return paths


if __name__ == "__main__":
    run_visualizations()
