# Retail Sales Pattern Mining & Inventory Optimization

An end-to-end, reproducible retail analytics project built with **Python + Jupyter**. It generates a realistic synthetic transaction dataset, mines market-basket patterns, forecasts weekly store-SKU demand, converts forecasts into inventory decisions, and delivers the results through an executed notebook, static charts, a Streamlit dashboard, and a Word/Markdown report.

> **Note:** the data is synthetic. The project demonstrates methodology and decision logic, not a guaranteed financial outcome for a specific retailer.

---

## 1. Headline results

| Area | Result |
|---|---|
| Dataset | 104 weeks, 8 stores, 45 SKUs, 90,000 baskets |
| Revenue | **$1.97M** at **54.1%** gross margin |
| Basket structure | 80.3% multi-item; average basket **$21.87** |
| Strongest rule | `Toothbrush 2pk → Toothpaste 100ml`, lift **8.90×**, confidence **56.8%** |
| Demand forecast | Global Poisson HistGradientBoosting, **32.8% WAPE** on 12-week holdout |
| Forecast gain | **28.8%** better than seasonal naive |
| Inventory backtest | Fill rate **92.7% → 96.5%** |
| Inventory cost | **$246.8k → $112.9k**, a **54.2%** reduction |
| Forward actions | 117 order-now pairs, 41 overstock pairs, **$28.5k** recommended order value |

All figures are generated from `outputs/kpis.json`; rerun the pipeline to refresh them.

---

## 2. Project structure

```text
retail-sales-optimization/
├── data/
│   ├── raw/                  # generated products, stores, transactions, inventory snapshot
│   └── processed/            # enriched transactions, daily/weekly panels, summaries
├── src/
│   ├── config.py             # paths, dates, service levels, palette
│   ├── generate_data.py      # reproducible synthetic basket generator
│   ├── preprocessing.py      # feature engineering, ABC classes, demand patterns
│   ├── pattern_mining.py     # FP-Growth rules and category affinity
│   ├── forecasting.py        # global demand model, holdout evaluation, future forecast
│   ├── inventory.py          # (R, Q) policy, recommendations, 52-week backtest
│   ├── visualize.py          # 15 report-ready charts
│   ├── build_notebook.py     # creates/executes/exports the Jupyter notebook
│   ├── build_report.py       # creates Markdown and Word reports
│   ├── dashboard.py          # Streamlit dashboard
│   └── run_pipeline.py       # one-command orchestration
├── notebooks/
│   ├── Retail_Sales_Pattern_Mining.ipynb   # executed analysis notebook
│   └── Retail_Sales_Pattern_Mining.html    # shareable HTML export
├── outputs/                  # rules, forecasts, recommendations, KPI JSON files
├── models/                   # fitted demand model
├── reports/
│   ├── figures/              # 15 PNG charts
│   ├── Retail_Sales_Pattern_Mining_Report.md
│   └── Retail_Sales_Pattern_Mining_Report.docx
├── requirements.txt
└── README.md
```

---

## 3. Quick start (Windows)

From this folder:

```powershell
# 1. Create and activate a virtual environment
py -3.14 -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Run the complete pipeline
python -m src.run_pipeline
```

The full pipeline generates data, preprocesses it, mines rules, trains the forecast model, optimizes inventory, builds charts, builds the report, and executes the notebook.

### Useful variants

```powershell
# Reuse existing raw data and skip notebook execution
python -m src.run_pipeline --skip-data --skip-notebook

# Regenerate everything with a different number of baskets
python -m src.run_pipeline --transactions 120000

# Rebuild only the dashboard inputs from existing outputs
python -m src.run_pipeline --skip-data --skip-notebook --skip-report --skip-charts
```

---

## 4. Launch the dashboard

```powershell
streamlit run src/dashboard.py
```

The dashboard has five tabs:

1. **Executive overview** — revenue, margin, category mix, store performance, headline findings.
2. **Sales patterns** — weekday/month heatmap, basket-size distribution, seasonality, demand patterns, top products.
3. **Basket rules** — filterable FP-Growth rules, lift/confidence scatter, category affinity heatmap.
4. **Demand forecast** — holdout metrics, store-SKU forecast with 80% interval, chain-level outlook.
5. **Inventory actions** — order/overstock map, policy backtest, downloadable recommendations.

Use the sidebar to filter by store, category and ABC class.

---

## 5. Open the notebook

```powershell
jupyter notebook notebooks/Retail_Sales_Pattern_Mining.ipynb
```

The committed notebook is already executed. It contains narrative, KPI tables, live charts from the processed data, embedded report figures, and conclusions. A standalone HTML copy is available at `notebooks/Retail_Sales_Pattern_Mining.html`.

To rebuild both files:

```powershell
python -m src.build_notebook
```

---

## 6. Methodology

### 6.1 Data generation

`src/generate_data.py` creates baskets rather than independent line items. Products have category-specific seasonality, price, cost, lead time, shelf life, pack size and MOQ. Stores differ by size and location type. Transactions include weekday effects, holiday peaks, promotions, channel and customer identifiers.

### 6.2 Preprocessing

- enrich line items with product/store attributes and gross margin;
- build a dense daily store-SKU grid and a weekly panel (360 series × 104 weeks);
- classify products by ABC revenue contribution;
- classify store-SKU demand using ADI and CV² into Smooth, Lumpy and Erratic patterns.

### 6.3 Market-basket mining

The most recent 52 weeks are converted into a transaction × product boolean matrix. FP-Growth finds frequent itemsets (min support 1%, max length 3). Rules are retained at confidence ≥ 25% and lift ≥ 1.2. Category affinity is computed from product-level rules.

### 6.4 Demand forecasting

A single **HistGradientBoostingRegressor** with Poisson loss is trained across all store-SKU series. Features include calendar terms, series identity, lags (1, 2, 4, 8), rolling means/volatility, promotion share, discount and price. The last 12 weeks are held out and forecast recursively so predictions are fed back as lags. The same window is scored with seasonal-naive and moving-average baselines.

### 6.5 Inventory optimization

For each store-SKU:

- **Safety stock** = `z × σ_daily × √(lead time + review period)`
- **Reorder point** = expected lead-time demand + `z × σ_daily × √lead time`
- **EOQ** = `√(2 × annual demand × ordering cost / holding cost per unit)`
- order quantity = EOQ rounded to case pack, at least MOQ, capped by shelf life and a 45-day practical ceiling.

ABC service levels are A = 97.5%, B = 95%, C = 90%. The current policy (10-day ROP, 28-day cover, 14-day order quantity) is compared with the recommended policy over the same realised demand in the final 52 weeks.

---

## 7. Outputs

### Tables

- `data/processed/series_summary.csv` — per-series demand statistics, ABC and pattern labels.
- `outputs/association_rules.csv` — support, confidence, lift and example transactions.
- `outputs/forecast_metrics.csv` — holdout MAE, RMSE, WAPE, bias.
- `outputs/forecast_future.csv` — 8-week store-SKU forecast with 80% intervals.
- `outputs/inventory_recommendations.csv` — full operational action list.
- `outputs/inventory_policy_comparison.csv` — current vs recommended policy costs and fill rate.
- `outputs/kpis.json` — all headline numbers used by the report and dashboard.

### Charts

`reports/figures/` contains 15 PNGs covering monthly revenue, weekday seasonality, category mix, basket size, top rules, rule scatter, category affinity, forecast examples, forecast accuracy, ABC pareto, inventory comparison/actions, demand patterns, store performance and future totals.

### Reports

- `reports/Retail_Sales_Pattern_Mining_Report.md`
- `reports/Retail_Sales_Pattern_Mining_Report.docx`

Both are generated from the pipeline outputs by `src/build_report.py`.

---

## 8. Validation

After a full run, check:

```powershell
python -c "import json,pathlib; p=pathlib.Path('outputs/kpis.json'); d=json.loads(p.read_text()); print(d['headline'])"
python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('src/dashboard.py', default_timeout=120); at.run(); print('exceptions:', len(at.exception)); print('tabs:', len(at.tabs))"
```

A healthy run prints 0 dashboard exceptions and 5 tabs.

---

## 9. Limitations and extensions

- Synthetic data limits external validity; results demonstrate the pipeline.
- Promotions are observed, not causal; incrementality needs controlled experiments.
- The forecast is weekly and global; daily, hierarchical and store-cluster models are extensions.
- The inventory backtest assumes deterministic lead times and lost sales; real systems need supplier MOQs, lead-time variability, storage constraints and substitute demand.
- Possible next steps: price elasticity, markdown optimization, multi-echelon inventory, and reinforcement learning for replenishment.
