"""Create, execute and export the analysis notebook.

The notebook is generated from a small set of Markdown/code cell definitions so
that it stays reproducible and can be rebuilt from the pipeline outputs.

Usage:
    python -m src.build_notebook
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert.exporters import HTMLExporter

try:
    from .config import NOTEBOOK_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_DIR
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import NOTEBOOK_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402


def md(source: str):
    return nbformat.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbformat.v4.new_code_cell(source.strip())


def create_notebook() -> nbformat.NotebookNode:
    cells = []

    cells.append(
        md(
            """
# Retail Sales Pattern Mining & Inventory Optimization

**End-to-end analysis of a synthetic multi-store retail dataset**

This notebook walks through the complete analytical story:

1. Dataset overview and business KPIs
2. Sales patterns and seasonality
3. Market-basket association rules
4. Weekly demand forecasting and holdout evaluation
5. Inventory policy design and backtest
6. Conclusions and operational recommendations

All numbers and tables below are read from the outputs produced by
`python -m src.run_pipeline`. The notebook is executed when the pipeline runs,
and an HTML export is saved beside it for easy sharing.
"""
        )
    )

    cells.append(
        code(
            r"""
%matplotlib inline

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display


def find_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "src" / "config.py").exists():
            return candidate
    raise RuntimeError("Could not find the project root containing src/config.py")


ROOT = find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURE_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_DIR

plt.rcParams.update(
    {
        "figure.figsize": (10, 4.5),
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda value: f"{value:,.2f}")

print(f"Project root: {ROOT}")
print(f"Raw data:     {RAW_DIR}")
print(f"Outputs:      {OUTPUT_DIR}")
"""
        )
    )

    cells.append(md("## 1. Dataset overview and business KPIs"))

    cells.append(
        code(
            r"""
base = json.loads((PROCESSED_DIR / "base_kpis.json").read_text(encoding="utf-8"))

kpi_table = pd.DataFrame(
    [
        ("Analysis window", f"{base['date_start']} to {base['date_end']}"),
        ("Stores", base["stores"]),
        ("SKUs", base["products"]),
        ("Transactions", f"{base['transactions']:,}"),
        ("Units sold", f"{base['units']:,}"),
        ("Revenue", f"${base['revenue']:,.0f}"),
        ("Gross margin", f"{base['margin_pct']:.1%}"),
        ("Average basket value", f"${base['avg_basket_value']:.2f}"),
        ("Average basket size", f"{base['avg_basket_items']:.2f} items"),
        ("Multi-item basket rate", f"{base['multi_item_rate']:.1%}"),
    ],
    columns=["KPI", "Value"],
)
display(kpi_table.style.hide(axis="index"))

transactions = pd.read_csv(RAW_DIR / "transactions.csv", parse_dates=["date"])
products = pd.read_csv(RAW_DIR / "products.csv")
stores = pd.read_csv(RAW_DIR / "stores.csv")
daily = pd.read_parquet(PROCESSED_DIR / "daily_sales.parquet")
weekly = pd.read_parquet(PROCESSED_DIR / "weekly_sales.parquet")

print(f"Raw transactions: {len(transactions):,} line items")
print(f"Date range:       {transactions['date'].min().date()} to {transactions['date'].max().date()}")
print(f"Missing values:   {int(transactions.isna().sum().sum())}")
print(f"Daily panel rows: {len(daily):,}")
print(f"Weekly panel rows:{len(weekly):,}")

display(transactions.head(5))
display(products.head(5))
"""
        )
    )

    cells.append(md("## 2. Sales patterns and seasonality"))

    cells.append(
        code(
            r"""
monthly = pd.read_csv(PROCESSED_DIR / "monthly_summary.csv", parse_dates=["month_start"])
if "days_covered" in monthly.columns:
    monthly = monthly[monthly["days_covered"] >= 20].copy()

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(monthly["month_start"], monthly["revenue"], color="#2E6F95", linewidth=2.5, label="Revenue")
ax.fill_between(monthly["month_start"], monthly["revenue"], color="#2E6F95", alpha=0.12)
ax.set_title("Monthly revenue and gross margin")
ax.set_ylabel("Revenue ($)")
ax.grid(False)
ax.legend(loc="upper left")

ax2 = ax.twinx()
ax2.plot(monthly["month_start"], monthly["margin_pct"], color="#E76F51", linewidth=2, linestyle="--", label="Gross margin %")
ax2.set_ylabel("Gross margin")
ax2.grid(False)
ax2.legend(loc="lower right")
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        code(
            r"""
heat = daily.copy()
heat["weekday"] = heat["date"].dt.strftime("%a")
heat["month"] = heat["date"].dt.month
pivot = heat.pivot_table(index="weekday", columns="month", values="revenue", aggfunc="mean")
pivot = pivot.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).reindex(columns=range(1, 13))
pivot.columns = [pd.Timestamp(2024, month, 1).strftime("%b") for month in pivot.columns]

fig, ax = plt.subplots(figsize=(11, 3.6))
image = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(pivot.columns)), pivot.columns)
ax.set_yticks(range(len(pivot.index)), pivot.index)
ax.set_title("Average daily revenue by weekday and month")
for row in range(pivot.shape[0]):
    for col in range(pivot.shape[1]):
        value = pivot.iloc[row, col]
        if pd.notna(value):
            ax.text(col, row, f"{value:,.0f}", ha="center", va="center", fontsize=7,
                    color="#17233C" if value < pivot.values.max() * 0.7 else "white")
fig.colorbar(image, ax=ax, label="Average revenue ($)")
plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        code(
            r"""
category_revenue = (
    pd.read_csv(PROCESSED_DIR / "product_summary.csv")[["category", "revenue", "margin"]]
    .groupby("category", as_index=False)
    .sum()
    .sort_values("revenue")
)
category_revenue["margin_pct"] = category_revenue["margin"] / category_revenue["revenue"]

baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
basket_sizes = baskets["items"].clip(upper=8).value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].barh(category_revenue["category"], category_revenue["revenue"], color="#2E6F95")
axes[0].set_title("Revenue by category")
axes[0].set_xlabel("Revenue ($)")
axes[1].bar(basket_sizes.index.astype(str), basket_sizes.values, color="#2A9D8F")
axes[1].set_title("Basket-size distribution")
axes[1].set_xlabel("Items per basket (8+ grouped)")
axes[1].set_ylabel("Baskets")
plt.tight_layout()
plt.show()

print(f"Average basket: {baskets['items'].mean():.2f} items")
print(f"Multi-item baskets: {(baskets['items'] > 1).mean():.1%}")
"""
        )
    )

    cells.append(
        code(
            r"""
display(
    Markdown(
        "Store performance, ABC concentration and the full set of report charts are in "
        "`reports/figures/`. Two examples are shown below."
    )
)
display(Image(filename=str(FIGURE_DIR / "14_store_performance.png"), width=900))
display(Image(filename=str(FIGURE_DIR / "10_abc_pareto.png"), width=900))
"""
        )
    )

    cells.append(md("## 3. Market-basket analysis"))

    cells.append(
        code(
            r"""
pattern = json.loads((OUTPUT_DIR / "pattern_kpis.json").read_text(encoding="utf-8"))

pattern_table = pd.DataFrame(
    [
        ("Baskets analysed", f"{pattern['baskets_analyzed']:,}"),
        ("Frequent itemsets", f"{pattern['frequent_itemsets']:,}"),
        ("Association rules", f"{pattern['rules']:,}"),
        ("Minimum support", f"{pattern['min_support']:.1%}"),
        ("Minimum confidence", f"{pattern['min_confidence']:.0%}"),
        ("Minimum lift", f"{pattern['min_lift']:.1f}"),
        ("Strongest rule", pattern["top_rule"]),
        ("Top rule lift", f"{pattern['top_lift']:.2f}x"),
        ("Top rule confidence", f"{pattern['top_rule_confidence']:.1%}"),
    ],
    columns=["Metric", "Value"],
)
display(pattern_table.style.hide(axis="index"))

rules = pd.read_csv(OUTPUT_DIR / "association_rules.csv")
rule_preview = rules.head(12)[["rule", "support", "confidence", "lift"]].copy()
rule_preview["support"] = rule_preview["support"].map(lambda value: f"{value:.1%}")
rule_preview["confidence"] = rule_preview["confidence"].map(lambda value: f"{value:.1%}")
rule_preview["lift"] = rule_preview["lift"].map(lambda value: f"{value:.2f}")
display(rule_preview.style.hide(axis="index"))
"""
        )
    )

    cells.append(
        code(
            r"""
display(Image(filename=str(FIGURE_DIR / "05_top_rules.png"), width=950))
display(Image(filename=str(FIGURE_DIR / "07_category_affinity.png"), width=950))

display(
    Markdown(
        '''
**Interpretation.** The strongest rules are functional complements rather than random
correlations: toothbrush → toothpaste, shampoo → conditioner, and laundry detergent →
paper towels. These are practical candidates for shelf adjacency, bundled offers and
occasion-based merchandising. High-lift, low-support rules are niche opportunities;
moderate-lift, high-support rules are better suited to broad campaigns.
'''
    )
)
"""
        )
    )

    cells.append(md("## 4. Demand forecasting"))

    cells.append(
        code(
            r"""
forecast = json.loads((OUTPUT_DIR / "forecast_kpis.json").read_text(encoding="utf-8"))

forecast_table = pd.DataFrame(
    [
        ("Model", forecast["model"]),
        ("Training rows", f"{forecast['train_rows']:,}"),
        ("Holdout rows", f"{forecast['test_rows']:,}"),
        ("Holdout weeks", forecast["test_weeks"]),
        ("Model WAPE", f"{forecast['model_wape']:.1%}"),
        ("Seasonal-naive WAPE", f"{forecast['naive_wape']:.1%}"),
        ("Moving-average WAPE", f"{forecast['moving_average_wape']:.1%}"),
        ("Improvement vs naive", f"{forecast['wape_improvement_vs_naive']:.1%}"),
        ("Model MAE", f"{forecast['model_mae']:.2f} units"),
        ("Model RMSE", f"{forecast['model_rmse']:.2f} units"),
        ("Forecast units (8 weeks)", f"{forecast['forecast_units_next_8_weeks']:,.0f}"),
        ("Forecast revenue (8 weeks)", f"${forecast['forecast_revenue_next_8_weeks']:,.0f}"),
    ],
    columns=["Metric", "Value"],
)
display(forecast_table.style.hide(axis="index"))

metrics = pd.read_csv(OUTPUT_DIR / "forecast_metrics.csv")
display(metrics.style.hide(axis="index").format({"mae": "{:.2f}", "rmse": "{:.2f}", "wape": "{:.1%}", "bias": "{:+.1%}"}))
"""
        )
    )

    cells.append(
        code(
            r"""
display(Image(filename=str(FIGURE_DIR / "09_forecast_accuracy.png"), width=950))
display(Image(filename=str(FIGURE_DIR / "08_forecast_example.png"), width=950))

future = pd.read_csv(OUTPUT_DIR / "forecast_future.csv", parse_dates=["week_start"])
future_preview = future.head(10)[
    ["store_id", "product_id", "week_start", "forecast_units", "lower_80", "upper_80", "abc_class"]
]
display(future_preview.style.hide(axis="index"))
"""
        )
    )

    cells.append(md("## 5. Inventory optimization and policy backtest"))

    cells.append(
        code(
            r"""
inventory = json.loads((OUTPUT_DIR / "inventory_kpis.json").read_text(encoding="utf-8"))

inventory_table = pd.DataFrame(
    [
        ("Backtest window", f"{inventory['simulation_start']} to {inventory['simulation_end']}"),
        ("Current fill rate", f"{inventory['current_fill_rate']:.1%}"),
        ("Optimized fill rate", f"{inventory['optimized_fill_rate']:.1%}"),
        ("Fill-rate gain", f"{inventory['fill_rate_gain_pp']:.1f} percentage points"),
        ("Current annual cost", f"${inventory['current_total_cost']:,.0f}"),
        ("Optimized annual cost", f"${inventory['optimized_total_cost']:,.0f}"),
        ("Cost saving", f"${inventory['total_cost_saving']:,.0f} ({inventory['total_cost_saving_pct']:.1%})"),
        ("Order-now pairs", f"{inventory['order_now_count']:,}"),
        ("Overstock pairs", f"{inventory['overstock_count']:,}"),
        ("Recommended order value", f"${inventory['recommended_order_value']:,.0f}"),
        ("Excess inventory value", f"${inventory['excess_inventory_value']:,.0f}"),
    ],
    columns=["Metric", "Value"],
)
display(inventory_table.style.hide(axis="index"))

comparison = pd.read_csv(OUTPUT_DIR / "inventory_policy_comparison.csv")
comparison_preview = comparison[
    ["policy", "avg_inventory_value", "fill_rate", "holding_cost", "ordering_cost", "stockout_cost", "total_cost"]
].copy()
display(
    comparison_preview.style.hide(axis="index").format(
        {
            "avg_inventory_value": "${:,.0f}",
            "fill_rate": "{:.1%}",
            "holding_cost": "${:,.0f}",
            "ordering_cost": "${:,.0f}",
            "stockout_cost": "${:,.0f}",
            "total_cost": "${:,.0f}",
        }
    )
)
"""
        )
    )

    cells.append(
        code(
            r"""
recommendations = pd.read_csv(OUTPUT_DIR / "inventory_recommendations.csv")
order_now = recommendations[recommendations["action"] == "Order now"].copy()
order_now = order_now.sort_values("recommended_order_value", ascending=False)
order_preview = order_now[
    [
        "store_name",
        "product_name",
        "abc_class",
        "on_hand_units",
        "reorder_point",
        "recommended_order_qty",
        "recommended_order_value",
        "stockout_risk",
    ]
].head(12)
order_preview["stockout_risk"] = order_preview["stockout_risk"].map(lambda value: f"{value:.0%}")
display(order_preview.style.hide(axis="index"))

display(Image(filename=str(FIGURE_DIR / "11_inventory_comparison.png"), width=950))
display(Image(filename=str(FIGURE_DIR / "12_inventory_actions.png"), width=950))
"""
        )
    )

    cells.append(md("## 6. Conclusions and next steps"))

    cells.append(
        code(
            r"""
display(
    Markdown(
        f'''
### Key findings

- **Baskets are structured.** {base['multi_item_rate']:.1%} of baskets contain more than one item, and the
  strongest rule is `{pattern['top_rule']}` with **{pattern['top_lift']:.2f}x lift**.
- **Demand is forecastable.** The global model reaches **{forecast['model_wape']:.1%} WAPE** on a 12-week
  holdout, improving on seasonal naive by **{forecast['wape_improvement_vs_naive']:.1%}**.
- **Policy design matters.** The recommended (R, Q) policy raises fill rate from
  **{inventory['current_fill_rate']:.1%}** to **{inventory['optimized_fill_rate']:.1%}** while lowering
  annual inventory cost by **{inventory['total_cost_saving_pct']:.1%}**.

### Recommended actions

1. Launch cross-sell plays around coffee/filters, chips/salsa, pasta/sauce and shampoo/conditioner.
2. Pilot the forecast-driven reorder point and EOQ policy in two stores before chain-wide rollout.
3. Review A-items weekly and use ABC-based service levels rather than one rule for every SKU.
4. Give lumpy and erratic series planner review; automate smooth, high-volume items.
5. Use the Streamlit dashboard for a weekly operating rhythm and track post-rollout fill rate,
   inventory value, stockout days and cross-sell attach rate.

### Limitations

The dataset is synthetic, promotions are not causal experiments, lead times are deterministic in the
backtest, and association rules are descriptive. Controlled tests and supplier-specific constraints
are required before financial claims can be made for a real retailer.
'''
    )
)
"""
        )
    )

    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        }
    )
    return notebook


def build_notebook(execute: bool = True) -> tuple[Path, Path]:
    notebook_path = NOTEBOOK_DIR / "Retail_Sales_Pattern_Mining.ipynb"
    html_path = NOTEBOOK_DIR / "Retail_Sales_Pattern_Mining.html"

    notebook = create_notebook()
    nbformat.write(notebook, notebook_path)
    print(f"Saved notebook: {notebook_path}")

    if execute:
        client = NotebookClient(
            notebook,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(NOTEBOOK_DIR)}},
            allow_errors=False,
        )
        client.execute()
        nbformat.write(notebook, notebook_path)
        print(f"Executed notebook: {notebook_path}")

    exporter = HTMLExporter(embed_images=True)
    html, _ = exporter.from_notebook_node(notebook)
    html_path.write_text(html, encoding="utf-8")
    print(f"Saved HTML export: {html_path}")

    return notebook_path, html_path


if __name__ == "__main__":
    build_notebook(execute=True)
