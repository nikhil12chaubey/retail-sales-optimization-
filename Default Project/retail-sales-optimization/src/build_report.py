"""Generate a submission-ready Markdown and Word report from pipeline outputs."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

try:
    from .config import FIGURE_DIR, OUTPUT_DIR, PROCESSED_DIR, REPORT_DIR
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import FIGURE_DIR, OUTPUT_DIR, PROCESSED_DIR, REPORT_DIR  # noqa: E402


NAVY = RGBColor(0x17, 0x23, 0x3C)
BLUE = RGBColor(0x2E, 0x6F, 0x95)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
CORAL = RGBColor(0xE7, 0x6F, 0x51)
MUTED = RGBColor(0x66, 0x70, 0x85)


def money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.1f}k"
    return f"${value:,.0f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def load_report_data() -> dict:
    kpis = json.loads((OUTPUT_DIR / "kpis.json").read_text(encoding="utf-8"))
    rules = pd.read_csv(OUTPUT_DIR / "association_rules.csv")
    metrics = pd.read_csv(OUTPUT_DIR / "forecast_metrics.csv")
    comparison = pd.read_csv(OUTPUT_DIR / "inventory_policy_comparison.csv")
    recommendations = pd.read_csv(OUTPUT_DIR / "inventory_recommendations.csv")
    series = pd.read_csv(PROCESSED_DIR / "series_summary.csv")
    products = pd.read_csv(PROCESSED_DIR / "product_summary.csv")
    return {
        "kpis": kpis,
        "rules": rules,
        "metrics": metrics,
        "comparison": comparison,
        "recommendations": recommendations,
        "series": series,
        "products": products,
    }


def build_markdown(data: dict) -> Path:
    kpis = data["kpis"]
    base = kpis["dataset"]
    pattern = kpis["patterns"]
    forecast = kpis["forecast"]
    inventory = kpis["inventory"]
    rules = data["rules"].head(10)
    metrics = data["metrics"]
    comparison = data["comparison"]
    recs = data["recommendations"]
    top_orders = recs[recs["action"] == "Order now"].head(10)

    rule_rows = "\n".join(
        f"| {row.rule} | {row.support:.1%} | {row.confidence:.1%} | {row.lift:.2f} |"
        for row in rules.itertuples(index=False)
    )
    metric_rows = "\n".join(
        f"| {row.model} | {row.mae:.2f} | {row.rmse:.2f} | {row.wape:.1%} | {row.bias:+.1%} |"
        for row in metrics.itertuples(index=False)
    )
    comp_rows = "\n".join(
        f"| {row.policy} | {money(row.avg_inventory_value)} | {row.fill_rate:.1%} | "
        f"{money(row.holding_cost)} | {money(row.ordering_cost)} | {money(row.stockout_cost)} | {money(row.total_cost)} |"
        for row in comparison.itertuples(index=False)
    )
    order_rows = "\n".join(
        f"| {row.store_name} | {row.product_name} | {row.abc_class} | {row.action} | "
        f"{row.on_hand_units:.0f} | {row.reorder_point:.1f} | {row.recommended_order_qty:.0f} | "
        f"{money(row.recommended_order_value)} |"
        for row in top_orders.itertuples(index=False)
    )
    abc_rows = "\n".join(
        f"| {abc} | {count:,} |" for abc, count in base["abc_counts"].items()
    )
    pattern_rows = "\n".join(
        f"| {pattern_name} | {count:,} |"
        for pattern_name, count in base["demand_pattern_counts"].items()
    )

    markdown = f"""# Retail Sales Pattern Mining & Inventory Optimization

**A data-mining and decision-support project for a multi-store specialty retailer**

Prepared: {date.today().strftime("%d %B %Y")}  
Dataset: {base['date_start']} to {base['date_end']} · 104 weeks · {base['stores']} stores · {base['products']} SKUs

---

## Executive summary

This project analyses two years of retail transaction data to answer three practical questions:

1. **What sells together?** Market-basket analysis identifies cross-sell and bundle opportunities.
2. **What will sell next?** A global machine-learning model forecasts weekly demand at store-SKU level.
3. **How much stock should each store hold?** Forecasts are converted into safety stock, reorder points and economic order quantities, then backtested against the current policy.

### Headline results

| Metric | Result |
|---|---:|
| Revenue analysed | {money(base['revenue'])} |
| Gross margin | {pct(base['margin_pct'])} |
| Transactions | {base['transactions']:,} |
| Average basket value | ${base['avg_basket_value']:,.2f} |
| Multi-item basket rate | {pct(base['multi_item_rate'])} |
| Strongest association rule | {pattern['top_rule']} |
| Top rule lift | {pattern['top_lift']:.2f}× |
| Forecast WAPE (12-week holdout) | {pct(forecast['model_wape'])} |
| Improvement over seasonal naive | {pct(forecast['wape_improvement_vs_naive'])} |
| Inventory cost saving (52-week backtest) | {pct(inventory['total_cost_saving_pct'])} |
| Fill-rate improvement | {inventory['fill_rate_gain_pp']:.1f} percentage points |

> **Bottom line:** the retailer can use existing basket structure to design targeted cross-sell
> campaigns, replace a one-size-fits-all days-of-cover rule with a forecast-driven (R, Q) policy,
> and improve service while reducing total inventory cost.

---

## 1. Business problem

A specialty retailer with eight stores and 45 SKUs faces three linked problems:

- **Assortment and cross-sell:** which products should be promoted together, and where should they be placed?
- **Demand uncertainty:** how many units of each SKU will each store sell next week?
- **Inventory trade-off:** how much safety stock is needed to protect service without tying up cash?

The current policy uses a simple days-of-cover rule: reorder when inventory falls below roughly
10 days of average demand and order a 14-day quantity. It does not explicitly account for lead time,
demand variability, service-level targets or ordering economics. The project tests a more disciplined
alternative.

### Objectives

1. Discover frequent itemsets and association rules with meaningful lift.
2. Quantify seasonality, weekday effects and demand-pattern heterogeneity.
3. Forecast weekly store-SKU demand and benchmark against naive methods.
4. Translate forecasts into inventory recommendations using ABC-based service levels.
5. Backtest the recommended policy on realised demand and estimate cost/service impact.

---

## 2. Data and methodology

### 2.1 Dataset

The project uses a reproducible synthetic dataset generated by `src/generate_data.py`. It is deliberately
constructed as **baskets**, not independent line items, so that cross-product affinities are realistic.

| Attribute | Value |
|---|---|
| Period | {base['date_start']} to {base['date_end']} (104 weeks) |
| Stores | {base['stores']} |
| SKUs | {base['products']} across 7 categories |
| Transactions | {base['transactions']:,} |
| Line items | {base['units']:,} units |
| Revenue | {money(base['revenue'])} |
| Gross margin | {pct(base['margin_pct'])} |
| Average basket | ${base['avg_basket_value']:,.2f} |

Demand includes day-of-week effects, holiday peaks, category seasonality, promotions, price variation,
store size and product-specific lead times. The data is synthetic but the structure is intentionally
retail-like: weekend peaks, November–December uplift, summer beverage demand, winter coffee/soup demand,
and repeatable complementary baskets.

### 2.2 Analytical pipeline

1. **Preprocessing:** enrich transactions, build a dense daily store-SKU grid, aggregate to weekly demand,
   compute ABC classes and demand patterns.
2. **Pattern mining:** FP-Growth frequent itemsets → association rules with support, confidence and lift.
3. **Forecasting:** global HistGradientBoostingRegressor with Poisson loss, calendar features, lags,
   rolling statistics, price and promotion features. Twelve-week holdout, recursive multi-step forecast.
4. **Inventory optimization:** safety stock, reorder point, order-up-to reference and EOQ, constrained by
   MOQ, case pack and shelf life. A 52-week backtest compares the current and recommended policies on the
   same realised demand.
5. **Reporting:** Jupyter notebook, static charts, interactive Streamlit dashboard and this report.

---

## 3. Sales patterns

![Monthly revenue](figures/01_monthly_revenue.png)

Monthly revenue shows a clear holiday peak in November–December, a post-holiday reset in January, and a
stable base business through the rest of the year. Gross margin is relatively stable, which means the
seasonal effect is mainly a volume effect rather than a mix or discounting effect.

![Sales heatmap](figures/02_sales_heatmap.png)

Weekend trading is materially stronger than mid-week trading, and the holiday months amplify that gap.
This supports weekend-specific staffing, replenishment and promotional timing.

![Category mix](figures/03_category_mix.png)

The category mix is diversified, with Beverages, Snacks, Pantry and Coffee & Tea contributing the largest
revenue pools. The margin percentages vary by category, so category-level growth is not equivalent to
margin-level growth.

![Basket size](figures/04_basket_size.png)

The average basket contains **{base['avg_basket_items']:.2f} items**, and **{pct(base['multi_item_rate'])}**
of baskets contain more than one item. This is the commercial foundation for basket-based cross-selling.

![Store performance](figures/14_store_performance.png)

Store performance tracks store size and location type, but the differences are not extreme. This suggests
that chain-wide assortment and policy decisions can be supplemented with store-level demand calibration.

---

## 4. Market-basket analysis

### 4.1 Method

Transactions from the most recent 52 weeks are converted into a transaction × product boolean matrix.
FP-Growth is used to find frequent itemsets (minimum support {pattern['min_support']:.1%}, maximum length 3).
Association rules are retained when confidence ≥ {pattern['min_confidence']:.0%} and lift ≥ {pattern['min_lift']:.1f}.

- **Support** = share of baskets containing the itemset.
- **Confidence** = P(consequent | antecedent).
- **Lift** = confidence ÷ baseline consequent probability. Lift > 1 means the items are bought together
  more often than chance.

### 4.2 Results

**{pattern['baskets_analyzed']:,}** multi-item baskets produced **{pattern['frequent_itemsets']:,}** frequent
itemsets and **{pattern['rules']:,}** qualified rules.

| Rule | Support | Confidence | Lift |
|---|---:|---:|---:|
{rule_rows}

![Top rules](figures/05_top_rules.png)

![Rule scatter](figures/06_rule_scatter.png)

![Category affinity](figures/07_category_affinity.png)

### 4.3 Interpretation

- The strongest rules are **functional complements** (toothbrush → toothpaste, shampoo → conditioner,
  laundry detergent → paper towels) rather than random correlations. This is exactly the pattern a
  retailer can operationalise.
- Category affinity is strongest within categories, but there are meaningful cross-category links such as
  Beverages ↔ Snacks. These are candidate end-cap, bundle or meal-solution plays.
- Rules with high lift but low support are niche opportunities; rules with moderate lift and high support
  are better for broad campaigns. The dashboard lets the user filter on both dimensions.

### 4.4 Recommended actions

1. **Bundle anchors with complements:** coffee + filters, chips + salsa, pasta + sauce, shampoo + conditioner.
2. **Use shelf adjacency for high-confidence pairs** and bundle pricing for high-lift/low-support pairs.
3. **Build occasion-based baskets:** movie night, taco night, breakfast, cleaning day.
4. **Measure incrementality:** compare promoted baskets against a matched control store before scaling.

---

## 5. Demand forecasting

### 5.1 Method

A single global model is trained across all store-SKU series. The target is weekly units. Features include:

- calendar: week of year, month, annual Fourier terms, trend index;
- series identity: store, product, category, store size, lead time, shelf life;
- demand history: lags 1, 2, 4 and 8 weeks, rolling means and rolling volatility;
- commercial drivers: promotion share, average discount, average selling price.

The last 12 weeks are held out. The model is evaluated recursively: it forecasts week 1, feeds that
prediction back as a lag, then forecasts week 2, and so on. This mirrors real planning rather than using
future actuals.

### 5.2 Results

| Model | MAE | RMSE | WAPE | Bias |
|---|---:|---:|---:|---:|
{metric_rows}

![Forecast accuracy](figures/09_forecast_accuracy.png)

The model reduces WAPE from **{pct(forecast['naive_wape'])}** for a seasonal-naive benchmark to
**{pct(forecast['model_wape'])}**, a **{pct(forecast['wape_improvement_vs_naive'])}** improvement.
The next-eight-week forecast totals **{forecast['forecast_units_next_8_weeks']:,.0f} units** and
**{money(forecast['forecast_revenue_next_8_weeks'])}** at planned prices.

![Forecast example](figures/08_forecast_example.png)

### 5.3 Interpretation

- The model is strongest in high-volume, stable categories (Snacks, Pantry, Coffee & Tea).
- Household and Personal Care are harder: lower weekly counts and more zero weeks create noisier series.
- Forecast uncertainty is wider for lumpy/intermittent series. The inventory policy uses that uncertainty
  explicitly through safety stock rather than treating all SKUs the same.
- Promotion and price features matter, but the largest gains come from recent demand level and seasonality.

---

## 6. Inventory optimization

### 6.1 Policy design

For each store-SKU, the recommended policy is:

- **Safety stock** = z × σ_daily × √(lead time + review period)
- **Reorder point (ROP)** = mean daily demand × lead time + z × σ_daily × √lead time
- **Order-up-to reference** = mean daily demand × (lead time + review period) + safety stock
- **Economic order quantity (EOQ)** = √(2 × annual demand × ordering cost ÷ holding cost per unit)
- **Recommended order quantity** = EOQ, rounded to case pack, at least MOQ, capped by shelf life and a
  45-day practical ceiling.

Service level is set by ABC class: **A = 97.5%, B = 95%, C = 90%**. This concentrates safety stock on the
SKUs that matter most to revenue.

### 6.2 Forward recommendations

The model identifies **{inventory['order_now_count']:,}** store-SKU combinations that should be ordered now,
with a total recommended order value of **{money(inventory['recommended_order_value'])}**. It also flags
**{inventory['overstock_count']:,}** overstock positions representing **{money(inventory['excess_inventory_value'])}**
of excess inventory.

| Store | Product | ABC | Action | On hand | ROP | Order qty | Order value |
|---|---|---|---:|---:|---:|---:|---:|
{order_rows}

![Inventory action map](figures/12_inventory_actions.png)

### 6.3 Policy backtest

The current and recommended policies are simulated day by day over the last 52 weeks using the same
realised demand. The current policy uses a 10-day reorder point and a 28-day cover reference with a 14-day
order quantity. The recommended policy uses lead-time demand plus safety stock and EOQ order quantities.

| Policy | Avg. inventory value | Fill rate | Holding | Ordering | Stockout | Total cost |
|---|---:|---:|---:|---:|---:|---:|
{comp_rows}

![Inventory comparison](figures/11_inventory_comparison.png)

The recommended policy improves fill rate from **{pct(inventory['current_fill_rate'])}** to
**{pct(inventory['optimized_fill_rate'])}** while reducing annual inventory cost by
**{pct(inventory['total_cost_saving_pct'])}**. The saving is driven mainly by fewer, larger orders: the
current policy orders too frequently, while the recommended policy uses EOQ and safety stock to protect
service with less administrative cost.

### 6.4 Demand-pattern portfolio

![Demand patterns](figures/13_demand_patterns.png)

| Pattern | Store-SKU series |
|---|---:|
{pattern_rows}

| ABC class | SKUs |
|---|---:|
{abc_rows}

Smooth series dominate, but there are enough lumpy and erratic series to justify differentiated service
levels and review policies. Lumpy series should be reviewed more carefully; intermittent series may be
better managed with min-max rules or vendor-managed inventory.

---

## 7. Business recommendations

1. **Launch four cross-sell plays first.** Coffee + filters, chips + salsa, pasta + sauce, and
   shampoo + conditioner have strong lift and intuitive customer logic.
2. **Move from days-of-cover to a forecast-driven (R, Q) policy.** Use the recommended ROP and EOQ,
   with ABC-based service levels. Pilot in two stores before chain-wide rollout.
3. **Create an A-item watchlist.** A-items drive most revenue and receive the highest service level;
   review their forecasts and stock positions weekly.
4. **Separate replenishment cadence by demand pattern.** Smooth/high-volume items can use automated EOQ;
   lumpy items need planner review and possibly smaller, more frequent orders.
5. **Use the dashboard as a weekly operating rhythm.** Review forecast exceptions, order-now list and
   overstock list in one meeting rather than three separate reports.
6. **Measure outcomes.** Track fill rate, inventory value, stockout days, promotion incrementality and
   cross-sell attach rate after rollout.

---

## 8. Limitations and future work

- The dataset is synthetic. Results demonstrate methodology and decision logic, not a guaranteed
  financial outcome for a specific retailer.
- The forecast model is global and weekly. Daily forecasting, hierarchical reconciliation and
  store-cluster models are natural extensions.
- Promotions are treated as an observed feature; a causal uplift model would be needed to optimise
  discount depth.
- The inventory backtest assumes deterministic lead times and lost sales. Real systems need lead-time
  variability, minimum order quantities by supplier, storage constraints and substitute demand.
- Association rules are descriptive. Incrementality should be tested with controlled experiments.
- Future work: price elasticity, markdown optimisation, supplier consolidation, multi-echelon inventory,
  and reinforcement learning for replenishment.

---

## 9. Reproducibility

### Project structure

```
retail-sales-optimization/
├── data/raw/                 # products, stores, transactions, inventory snapshot
├── data/processed/           # daily/weekly panels, summaries, diagnostics
├── src/
│   ├── generate_data.py      # synthetic basket generator
│   ├── preprocessing.py      # feature engineering, ABC, demand patterns
│   ├── pattern_mining.py     # FP-Growth + association rules
│   ├── forecasting.py        # global demand model + evaluation
│   ├── inventory.py          # policy design + 52-week backtest
│   ├── visualize.py          # report-ready charts
│   ├── dashboard.py          # Streamlit app
│   ├── build_report.py       # Markdown + Word report
│   ├── build_notebook.py     # executed analysis notebook
│   └── run_pipeline.py       # one-command orchestration
├── notebooks/                # executed Jupyter notebook + HTML export
├── outputs/                  # rules, forecasts, recommendations, KPIs
├── models/                   # fitted demand model
└── reports/                  # report, figures, this document
```

### Commands

```bash
# Create environment
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt

# Run everything
python -m src.run_pipeline

# Reuse existing data and skip notebook execution
python -m src.run_pipeline --skip-data --skip-notebook

# Launch the dashboard
streamlit run src/dashboard.py

# Open the notebook
jupyter notebook notebooks/Retail_Sales_Pattern_Mining.ipynb
```

---

## Appendix: top rules

| Rule | Support | Confidence | Lift |
|---|---:|---:|---:|
{rule_rows}

---

*This report was generated automatically from the pipeline outputs. Figures are stored in `reports/figures/`.*
"""
    path = REPORT_DIR / "Retail_Sales_Pattern_Mining_Report.md"
    path.write_text(markdown, encoding="utf-8")
    print(f"Saved Markdown report: {path}")
    return path


def _set_cell_shading(cell, color: str) -> None:
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(shading)


def _add_table(doc: Document, dataframe: pd.DataFrame, font_size: int = 8) -> None:
    table = doc.add_table(rows=1, cols=len(dataframe.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Light Grid Accent 1"
    header = table.rows[0].cells
    for i, column in enumerate(dataframe.columns):
        header[i].text = str(column)
        for paragraph in header[i].paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(font_size)
    for _, row in dataframe.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            for paragraph in cells[i].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    doc.add_paragraph()


def _add_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _add_picture(doc: Document, filename: str, caption: str, width: float = 6.4) -> None:
    path = FIGURE_DIR / filename
    if not path.exists():
        return
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    _add_caption(doc, caption)


def _add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def build_docx(data: dict) -> Path:
    kpis = data["kpis"]
    base = kpis["dataset"]
    pattern = kpis["patterns"]
    forecast = kpis["forecast"]
    inventory = kpis["inventory"]
    rules = data["rules"].head(8)
    metrics = data["metrics"]
    comparison = data["comparison"]
    recs = data["recommendations"]
    top_orders = recs[recs["action"] == "Order now"].head(8)

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(10.5)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[style_name].font.name = "Calibri"
        styles[style_name].font.color.rgb = NAVY
    styles["Heading 1"].font.size = Pt(18)
    styles["Heading 2"].font.size = Pt(13)
    styles["Heading 3"].font.size = Pt(11)

    # Footer with page number.
    footer = section.footer.paragraphs[0]
    footer.text = "RetailPulse  |  Retail Sales Pattern Mining & Inventory Optimization  |  Page "
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.runs[0].font.size = Pt(8)
    footer.runs[0].font.color.rgb = MUTED
    _add_page_number(footer)

    # Title page.
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Retail Sales Pattern Mining\n& Inventory Optimization")
    run.bold = True
    run.font.size = Pt(28)
    run.font.color.rgb = NAVY

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("A data-mining and decision-support project for a multi-store specialty retailer")
    run.font.size = Pt(12)
    run.font.color.rgb = BLUE

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = meta.add_run(
        f"{date.today().strftime('%d %B %Y')}\n"
        f"{base['date_start']} to {base['date_end']} · 104 weeks · {base['stores']} stores · {base['products']} SKUs"
    )
    run.font.size = Pt(9.5)
    run.font.color.rgb = MUTED

    doc.add_paragraph()
    doc.add_heading("Executive summary", level=1)
    doc.add_paragraph(
        "This project analyses two years of retail transaction data to find cross-sell patterns, forecast "
        "weekly store-SKU demand, and convert those forecasts into inventory policy. The result is a "
        "reproducible analytics pipeline, an executed notebook, a dashboard and a set of operational recommendations."
    )
    doc.add_paragraph(
        f"The analysed business generated {money(base['revenue'])} of revenue at a {pct(base['margin_pct'])} gross margin "
        f"across {base['transactions']:,} transactions. The average basket was ${base['avg_basket_value']:,.2f}, and "
        f"{pct(base['multi_item_rate'])} of baskets contained more than one item. The strongest association rule was "
        f"{pattern['top_rule']} with lift {pattern['top_lift']:.2f}×."
    )
    doc.add_paragraph(
        f"The demand model achieved {pct(forecast['model_wape'])} WAPE on a 12-week holdout, a "
        f"{pct(forecast['wape_improvement_vs_naive'])} improvement over a seasonal-naive benchmark. In a 52-week "
        f"inventory backtest, the recommended policy improved fill rate from {pct(inventory['current_fill_rate'])} to "
        f"{pct(inventory['optimized_fill_rate'])} while reducing annual inventory cost by "
        f"{pct(inventory['total_cost_saving_pct'])}."
    )

    doc.add_heading("Headline results", level=2)
    headline = pd.DataFrame(
        [
            ("Revenue analysed", money(base["revenue"])),
            ("Gross margin", pct(base["margin_pct"])),
            ("Transactions", f"{base['transactions']:,}"),
            ("Average basket", f"${base['avg_basket_value']:,.2f}"),
            ("Multi-item basket rate", pct(base["multi_item_rate"])),
            ("Top association rule", pattern["top_rule"]),
            ("Top rule lift", f"{pattern['top_lift']:.2f}×"),
            ("Forecast WAPE", pct(forecast["model_wape"])),
            ("Improvement vs seasonal naive", pct(forecast["wape_improvement_vs_naive"])),
            ("Inventory cost saving", pct(inventory["total_cost_saving_pct"])),
            ("Fill-rate gain", f"{inventory['fill_rate_gain_pp']:.1f} pp"),
        ],
        columns=["Metric", "Result"],
    )
    _add_table(doc, headline, font_size=9)

    doc.add_page_break()

    # Business problem.
    doc.add_heading("1. Business problem", level=1)
    doc.add_paragraph(
        "A specialty retailer with eight stores and 45 SKUs faces three linked problems: which products "
        "sell together, how much each store-SKU will sell next week, and how much safety stock is needed "
        "to protect service without tying up cash. The current policy uses a simple days-of-cover rule "
        "that does not explicitly account for lead time, demand variability, service-level targets or "
        "ordering economics."
    )
    doc.add_heading("Objectives", level=2)
    for text in [
        "Discover frequent itemsets and association rules with meaningful lift.",
        "Quantify seasonality, weekday effects and demand-pattern heterogeneity.",
        "Forecast weekly store-SKU demand and benchmark against naive methods.",
        "Translate forecasts into inventory recommendations using ABC-based service levels.",
        "Backtest the recommended policy on realised demand and estimate cost/service impact.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    # Data and methodology.
    doc.add_heading("2. Data and methodology", level=1)
    doc.add_paragraph(
        "The project uses a reproducible synthetic dataset generated as baskets rather than independent line "
        "items, so cross-product affinities are realistic. Demand includes day-of-week effects, holiday peaks, "
        "category seasonality, promotions, price variation, store size and product-specific lead times."
    )
    dataset_table = pd.DataFrame(
        [
            ("Period", f"{base['date_start']} to {base['date_end']} (104 weeks)"),
            ("Stores", f"{base['stores']}"),
            ("SKUs", f"{base['products']} across 7 categories"),
            ("Transactions", f"{base['transactions']:,}"),
            ("Units", f"{base['units']:,}"),
            ("Revenue", money(base["revenue"])),
            ("Gross margin", pct(base["margin_pct"])),
            ("Average basket", f"${base['avg_basket_value']:,.2f}"),
        ],
        columns=["Attribute", "Value"],
    )
    _add_table(doc, dataset_table, font_size=9)
    doc.add_paragraph(
        "The pipeline runs in five stages: preprocessing and diagnostics; FP-Growth market-basket mining; "
        "global demand forecasting with a 12-week holdout; inventory policy design and a 52-week backtest; "
        "and reporting through charts, notebook and dashboard."
    )

    # Sales patterns.
    doc.add_heading("3. Sales patterns", level=1)
    doc.add_paragraph(
        "Revenue shows a clear November–December peak, a January reset and a stable base business through "
        "the rest of the year. Gross margin is relatively stable, so the seasonal effect is mainly a volume "
        "effect rather than a mix or discounting effect. Weekend trading is materially stronger than mid-week "
        "trading, supporting weekend-specific staffing and replenishment."
    )
    _add_picture(doc, "01_monthly_revenue.png", "Figure 1. Monthly revenue and gross margin.")
    _add_picture(doc, "02_sales_heatmap.png", "Figure 2. Average daily revenue by weekday and month.")
    _add_picture(doc, "03_category_mix.png", "Figure 3. Revenue and margin contribution by category.")
    doc.add_paragraph(
        f"The average basket contains {base['avg_basket_items']:.2f} items, and {pct(base['multi_item_rate'])} "
        "of baskets contain more than one item. This is the commercial foundation for basket-based cross-selling."
    )
    _add_picture(doc, "04_basket_size.png", "Figure 4. Basket-size distribution.")

    doc.add_page_break()

    # Pattern mining.
    doc.add_heading("4. Market-basket analysis", level=1)
    doc.add_paragraph(
        f"Transactions from the most recent 52 weeks are converted into a transaction × product boolean matrix. "
        f"FP-Growth is used with minimum support {pattern['min_support']:.1%} and maximum itemset length 3. "
        f"Rules are retained when confidence ≥ {pattern['min_confidence']:.0%} and lift ≥ {pattern['min_lift']:.1f}. "
        f"The analysis covered {pattern['baskets_analyzed']:,} multi-item baskets, produced "
        f"{pattern['frequent_itemsets']:,} frequent itemsets and {pattern['rules']:,} qualified rules."
    )
    rule_table = rules[["rule", "support", "confidence", "lift"]].copy()
    rule_table["support"] = rule_table["support"].map(lambda x: f"{x:.1%}")
    rule_table["confidence"] = rule_table["confidence"].map(lambda x: f"{x:.1%}")
    rule_table["lift"] = rule_table["lift"].map(lambda x: f"{x:.2f}")
    rule_table.columns = ["Rule", "Support", "Confidence", "Lift"]
    _add_table(doc, rule_table, font_size=8)
    _add_picture(doc, "05_top_rules.png", "Figure 5. Top association rules by lift.")
    _add_picture(doc, "06_rule_scatter.png", "Figure 6. Rule support vs confidence, bubble size = lift.")
    _add_picture(doc, "07_category_affinity.png", "Figure 7. Cross-category affinity (lift).")
    doc.add_paragraph(
        "The strongest rules are functional complements rather than random correlations: toothbrush → toothpaste, "
        "shampoo → conditioner, laundry detergent → paper towels. These are directly operationalisable through "
        "shelf adjacency, bundles and occasion-based merchandising. High-lift/low-support rules are niche "
        "opportunities; moderate-lift/high-support rules are better for broad campaigns."
    )

    # Forecasting.
    doc.add_heading("5. Demand forecasting", level=1)
    doc.add_paragraph(
        "A single global model is trained across all store-SKU series using calendar features, series identity, "
        "lagged demand, rolling volatility, promotion share, discount and price. The last 12 weeks are held out "
        "and the model is evaluated recursively, feeding each prediction back as a lag."
    )
    metric_table = metrics.copy()
    metric_table["mae"] = metric_table["mae"].map(lambda x: f"{x:.2f}")
    metric_table["rmse"] = metric_table["rmse"].map(lambda x: f"{x:.2f}")
    metric_table["wape"] = metric_table["wape"].map(lambda x: f"{x:.1%}")
    metric_table["bias"] = metric_table["bias"].map(lambda x: f"{x:+.1%}")
    metric_table.columns = ["Model", "MAE", "RMSE", "WAPE", "Bias", "Observations"]
    _add_table(doc, metric_table, font_size=8)
    doc.add_paragraph(
        f"The model reduces WAPE from {pct(forecast['naive_wape'])} for a seasonal-naive benchmark to "
        f"{pct(forecast['model_wape'])}, a {pct(forecast['wape_improvement_vs_naive'])} improvement. "
        f"The next-eight-week forecast totals {forecast['forecast_units_next_8_weeks']:,.0f} units and "
        f"{money(forecast['forecast_revenue_next_8_weeks'])} at planned prices."
    )
    _add_picture(doc, "09_forecast_accuracy.png", "Figure 8. Forecast accuracy by model and category.")
    _add_picture(doc, "08_forecast_example.png", "Figure 9. Example store-SKU forecast with 80% interval.")

    # Inventory.
    doc.add_heading("6. Inventory optimization", level=1)
    doc.add_paragraph(
        "For each store-SKU, the recommended policy sets safety stock from demand variability and lead time, "
        "sets a reorder point from expected lead-time demand plus safety stock, and orders an economic order "
        "quantity constrained by MOQ, case pack and shelf life. Service level is set by ABC class: "
        "A = 97.5%, B = 95%, C = 90%."
    )
    comp_table = comparison.copy()
    for col in ["avg_inventory_value", "holding_cost", "ordering_cost", "stockout_cost", "total_cost"]:
        comp_table[col] = comp_table[col].map(money)
    comp_table["fill_rate"] = comp_table["fill_rate"].map(lambda x: f"{x:.1%}")
    comp_table = comp_table[
        ["policy", "avg_inventory_value", "fill_rate", "holding_cost", "ordering_cost", "stockout_cost", "total_cost"]
    ]
    comp_table.columns = ["Policy", "Avg. inventory value", "Fill rate", "Holding", "Ordering", "Stockout", "Total cost"]
    _add_table(doc, comp_table, font_size=8)
    doc.add_paragraph(
        f"The recommended policy improves fill rate from {pct(inventory['current_fill_rate'])} to "
        f"{pct(inventory['optimized_fill_rate'])} while reducing annual inventory cost by "
        f"{pct(inventory['total_cost_saving_pct'])}. The saving is driven mainly by fewer, larger orders: "
        "the current policy orders too frequently, while the recommended policy uses EOQ and safety stock "
        "to protect service with less administrative cost."
    )
    _add_picture(doc, "11_inventory_comparison.png", "Figure 10. Annual inventory cost and average inventory value.")
    _add_picture(doc, "12_inventory_actions.png", "Figure 11. Inventory action map.")
    _add_picture(doc, "13_demand_patterns.png", "Figure 12. Demand-pattern classification by ABC class.")

    doc.add_paragraph(
        f"The forward-looking list flags {inventory['order_now_count']:,} store-SKU combinations for immediate "
        f"ordering, worth {money(inventory['recommended_order_value'])}, and {inventory['overstock_count']:,} "
        f"overstock positions worth {money(inventory['excess_inventory_value'])}."
    )
    order_table = top_orders[
        [
            "store_name",
            "product_name",
            "abc_class",
            "action",
            "on_hand_units",
            "reorder_point",
            "recommended_order_qty",
            "recommended_order_value",
        ]
    ].copy()
    order_table["on_hand_units"] = order_table["on_hand_units"].map(lambda x: f"{x:.0f}")
    order_table["reorder_point"] = order_table["reorder_point"].map(lambda x: f"{x:.1f}")
    order_table["recommended_order_qty"] = order_table["recommended_order_qty"].map(lambda x: f"{x:.0f}")
    order_table["recommended_order_value"] = order_table["recommended_order_value"].map(money)
    order_table.columns = ["Store", "Product", "ABC", "Action", "On hand", "ROP", "Order qty", "Order value"]
    _add_table(doc, order_table, font_size=7.5)

    doc.add_page_break()

    # Recommendations.
    doc.add_heading("7. Business recommendations", level=1)
    recommendations = [
        "Launch four cross-sell plays first: coffee + filters, chips + salsa, pasta + sauce, and shampoo + conditioner.",
        "Move from days-of-cover to a forecast-driven (R, Q) policy, piloting in two stores before chain-wide rollout.",
        "Create an A-item watchlist and review its forecasts and stock positions weekly.",
        "Separate replenishment cadence by demand pattern: automated EOQ for smooth/high-volume items, planner review for lumpy items.",
        "Use the dashboard as a weekly operating rhythm: forecast exceptions, order-now list and overstock list in one meeting.",
        "Track fill rate, inventory value, stockout days, promotion incrementality and cross-sell attach rate after rollout.",
    ]
    for text in recommendations:
        doc.add_paragraph(text, style="List Number")

    # Limitations.
    doc.add_heading("8. Limitations and future work", level=1)
    for text in [
        "The dataset is synthetic; results demonstrate methodology and decision logic, not a guaranteed financial outcome.",
        "The forecast model is global and weekly. Daily forecasting, hierarchical reconciliation and store-cluster models are natural extensions.",
        "Promotions are treated as an observed feature; a causal uplift model would be needed to optimise discount depth.",
        "The inventory backtest assumes deterministic lead times and lost sales. Real systems need lead-time variability, supplier MOQs, storage constraints and substitutes.",
        "Association rules are descriptive. Incrementality should be tested with controlled experiments.",
        "Future work: price elasticity, markdown optimisation, supplier consolidation, multi-echelon inventory and reinforcement learning for replenishment.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    # Reproducibility.
    doc.add_heading("9. Reproducibility", level=1)
    doc.add_paragraph("Run the complete pipeline with:")
    code = doc.add_paragraph()
    run = code.add_run("python -m src.run_pipeline")
    run.font.name = "Consolas"
    run.font.size = Pt(9.5)
    run.font.color.rgb = BLUE
    doc.add_paragraph(
        "The pipeline writes charts to reports/figures, tables to outputs, the fitted model to models, "
        "the executed notebook to notebooks, and this report to reports. Launch the dashboard with "
        "streamlit run src/dashboard.py."
    )

    path = REPORT_DIR / "Retail_Sales_Pattern_Mining_Report.docx"
    doc.save(path)
    print(f"Saved Word report: {path}")
    return path


def build_report() -> tuple[Path, Path]:
    data = load_report_data()
    markdown_path = build_markdown(data)
    docx_path = build_docx(data)
    return markdown_path, docx_path


if __name__ == "__main__":
    build_report()
