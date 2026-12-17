"""Run the complete retail analytics pipeline end to end.

Usage (from the project root):
    python -m src.run_pipeline
    python -m src.run_pipeline --skip-data --skip-notebook
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

try:
    from .config import OUTPUT_DIR, PROCESSED_DIR, RAW_DIR
    from .forecasting import run_forecasting
    from .generate_data import generate_all
    from .inventory import run_inventory
    from .pattern_mining import run_pattern_mining
    from .preprocessing import run_preprocessing
    from .visualize import run_visualizations
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import OUTPUT_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402
    from src.forecasting import run_forecasting  # noqa: E402
    from src.generate_data import generate_all  # noqa: E402
    from src.inventory import run_inventory  # noqa: E402
    from src.pattern_mining import run_pattern_mining  # noqa: E402
    from src.preprocessing import run_preprocessing  # noqa: E402
    from src.visualize import run_visualizations  # noqa: E402


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def build_combined_kpis() -> dict:
    base = _read_json(PROCESSED_DIR / "base_kpis.json")
    pattern = _read_json(OUTPUT_DIR / "pattern_kpis.json")
    forecast = _read_json(OUTPUT_DIR / "forecast_kpis.json")
    inventory = _read_json(OUTPUT_DIR / "inventory_kpis.json")
    combined = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": base,
        "patterns": pattern,
        "forecast": forecast,
        "inventory": inventory,
        "headline": {
            "revenue": base.get("revenue"),
            "gross_margin_pct": base.get("margin_pct"),
            "transactions": base.get("transactions"),
            "avg_basket_value": base.get("avg_basket_value"),
            "top_rule": pattern.get("top_rule"),
            "top_lift": pattern.get("top_lift"),
            "forecast_wape": forecast.get("model_wape"),
            "forecast_improvement_vs_naive": forecast.get("wape_improvement_vs_naive"),
            "inventory_cost_saving_pct": inventory.get("total_cost_saving_pct"),
            "fill_rate_gain_pp": inventory.get("fill_rate_gain_pp"),
            "recommended_order_value": inventory.get("recommended_order_value"),
        },
    }
    (OUTPUT_DIR / "kpis.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the retail analytics pipeline.")
    parser.add_argument("--transactions", type=int, default=90_000)
    parser.add_argument("--skip-data", action="store_true", help="Reuse existing raw CSV files.")
    parser.add_argument("--skip-notebook", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--skip-charts", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    print("=" * 78)
    print("RETAIL SALES PATTERN MINING & INVENTORY OPTIMIZATION")
    print("=" * 78)

    if not args.skip_data:
        print("\n[1/6] Generating synthetic retail data...")
        generate_all(args.transactions)
    else:
        required = [RAW_DIR / "transactions.csv", RAW_DIR / "products.csv", RAW_DIR / "stores.csv"]
        if not all(path.exists() for path in required):
            raise FileNotFoundError("Raw data missing; run without --skip-data first.")
        print("\n[1/6] Using existing raw data.")

    print("\n[2/6] Preprocessing, demand diagnostics and ABC analysis...")
    data = run_preprocessing()

    print("\n[3/6] Mining market-basket patterns...")
    pattern = run_pattern_mining(data["enriched"])

    print("\n[4/6] Forecasting weekly demand...")
    forecast = run_forecasting(
        weekly=data["weekly"],
        products=data["products"],
        stores=data["stores"],
        series=data["series"],
    )

    print("\n[5/6] Optimizing inventory and backtesting the policy...")
    inventory = run_inventory(
        series=data["series"],
        forecast=forecast["future"],
        inventory=data["inventory"],
        daily=data["daily"],
        products=data["products"],
        stores=data["stores"],
    )

    if not args.skip_charts:
        print("\n[6/6] Building charts...")
        run_visualizations()
    else:
        print("\n[6/6] Skipping charts.")

    kpis = build_combined_kpis()

    if not args.skip_report:
        print("\nBuilding Markdown and Word reports...")
        from src.build_report import build_report

        build_report()

    if not args.skip_notebook:
        print("\nBuilding and executing the Jupyter notebook...")
        from src.build_notebook import build_notebook

        build_notebook(execute=True)

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 78)
    print("PIPELINE COMPLETE")
    print("=" * 78)
    print(f"Revenue:              ${kpis['headline']['revenue']:,.0f}")
    print(f"Gross margin:         {kpis['headline']['gross_margin_pct']:.1%}")
    print(f"Top association rule: {kpis['headline']['top_rule']}")
    print(f"Forecast WAPE:        {kpis['headline']['forecast_wape']:.1%}")
    print(f"Inventory savings:    {kpis['headline']['inventory_cost_saving_pct']:.1%}")
    print(f"Fill-rate gain:       {kpis['headline']['fill_rate_gain_pp']:.1f} pp")
    print(f"Elapsed:              {elapsed / 60:.1f} minutes")
    print(f"Outputs:              {OUTPUT_DIR}")
    print(f"Charts:               {OUTPUT_DIR.parent / 'reports' / 'figures'}")


if __name__ == "__main__":
    main()
