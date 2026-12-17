"""Data loading, feature engineering and SKU/store diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import (
        END_DATE,
        PROCESSED_DIR,
        RAW_DIR,
        START_DATE,
        SERVICE_LEVEL_BY_ABC,
    )
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # noqa: E402
        END_DATE,
        PROCESSED_DIR,
        RAW_DIR,
        START_DATE,
        SERVICE_LEVEL_BY_ABC,
    )


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    products = pd.read_csv(RAW_DIR / "products.csv")
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    transactions = pd.read_csv(RAW_DIR / "transactions.csv", parse_dates=["date"])
    inventory = pd.read_csv(RAW_DIR / "inventory_snapshot.csv", parse_dates=["last_order_date"])
    return products, stores, transactions, inventory


def enrich_transactions(
    transactions: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame
) -> pd.DataFrame:
    df = transactions.merge(products, on="product_id", how="left", validate="many_to_one")
    df = df.merge(stores, on="store_id", how="left", validate="many_to_one")
    df["cost_amount"] = (df["quantity"] * df["unit_cost"]).round(2)
    df["gross_margin"] = (df["sales_amount"] - df["cost_amount"]).round(2)
    df["promo_units"] = np.where(df["promotion"], df["quantity"], 0)
    df["discount_value"] = df["discount_pct"] * df["quantity"]
    df["date"] = pd.to_datetime(df["date"])
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df["day_of_week"] = df["date"].dt.day_of_week
    df["day_name"] = df["date"].dt.strftime("%a")
    df["is_weekend"] = df["day_of_week"].isin([5, 6])
    df["quarter"] = df["date"].dt.quarter
    return df


def build_daily_grid(df: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    grid = (
        pd.MultiIndex.from_product(
            [dates, stores["store_id"], products["product_id"]],
            names=["date", "store_id", "product_id"],
        )
        .to_frame(index=False)
    )
    daily = (
        df.groupby(["date", "store_id", "product_id"], as_index=False)
        .agg(
            units=("quantity", "sum"),
            revenue=("sales_amount", "sum"),
            cost=("cost_amount", "sum"),
            gross_margin=("gross_margin", "sum"),
            lines=("transaction_id", "size"),
            promo_lines=("promotion", "sum"),
            promo_units=("promo_units", "sum"),
            discount_value=("discount_value", "sum"),
        )
    )
    daily = grid.merge(daily, on=["date", "store_id", "product_id"], how="left")
    daily[["units", "revenue", "cost", "gross_margin", "lines", "promo_lines", "promo_units", "discount_value"]] = (
        daily[["units", "revenue", "cost", "gross_margin", "lines", "promo_lines", "promo_units", "discount_value"]]
        .fillna(0)
        .astype(float)
    )
    daily["week_start"] = daily["date"] - pd.to_timedelta(daily["date"].dt.day_of_week, unit="D")
    daily["avg_price"] = np.where(daily["units"] > 0, daily["revenue"] / daily["units"], np.nan)
    daily["promo_share"] = np.where(daily["lines"] > 0, daily["promo_lines"] / daily["lines"], 0.0)
    daily["avg_discount"] = np.where(
        daily["units"] > 0, daily["discount_value"] / daily["units"], 0.0
    )
    return daily


def build_weekly_panel(daily: pd.DataFrame) -> pd.DataFrame:
    weekly = (
        daily.groupby(["week_start", "store_id", "product_id"], as_index=False)
        .agg(
            units=("units", "sum"),
            revenue=("revenue", "sum"),
            cost=("cost", "sum"),
            gross_margin=("gross_margin", "sum"),
            lines=("lines", "sum"),
            promo_lines=("promo_lines", "sum"),
            promo_units=("promo_units", "sum"),
            discount_value=("discount_value", "sum"),
        )
    )
    weekly["avg_price"] = np.where(weekly["units"] > 0, weekly["revenue"] / weekly["units"], np.nan)
    weekly["promo_share"] = np.where(weekly["lines"] > 0, weekly["promo_lines"] / weekly["lines"], 0.0)
    weekly["avg_discount"] = np.where(
        weekly["units"] > 0, weekly["discount_value"] / weekly["units"], 0.0
    )
    weekly["week_of_year"] = weekly["week_start"].dt.isocalendar().week.astype(int)
    weekly["month"] = weekly["week_start"].dt.month
    weekly["year"] = weekly["week_start"].dt.year
    weekly["sin_annual"] = np.sin(2 * np.pi * weekly["week_of_year"] / 52.0)
    weekly["cos_annual"] = np.cos(2 * np.pi * weekly["week_of_year"] / 52.0)
    weekly["week_index"] = ((weekly["week_start"] - weekly["week_start"].min()).dt.days // 7).astype(int)
    return weekly.sort_values(["store_id", "product_id", "week_start"]).reset_index(drop=True)


def _demand_pattern(adi: float, cv2: float) -> str:
    if adi < 1.32 and cv2 < 0.49:
        return "Smooth"
    if adi >= 1.32 and cv2 < 0.49:
        return "Intermittent"
    if adi < 1.32 and cv2 >= 0.49:
        return "Erratic"
    return "Lumpy"


def build_series_summary(
    daily: pd.DataFrame, weekly: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    last_year_start = pd.Timestamp(END_DATE) - pd.Timedelta(days=364)
    recent = daily[daily["date"] > last_year_start]

    product_revenue = (
        recent.groupby("product_id", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
    )
    product_revenue["revenue_share"] = product_revenue["revenue"] / product_revenue["revenue"].sum()
    product_revenue["cum_share"] = product_revenue["revenue_share"].cumsum()
    product_revenue["abc_class"] = np.select(
        [product_revenue["cum_share"] <= 0.70, product_revenue["cum_share"] <= 0.90],
        ["A", "B"],
        default="C",
    )
    abc_map = dict(zip(product_revenue["product_id"], product_revenue["abc_class"]))

    stats = (
        weekly.groupby(["store_id", "product_id"], as_index=False)
        .agg(
            total_units=("units", "sum"),
            total_revenue=("revenue", "sum"),
            total_margin=("gross_margin", "sum"),
            avg_weekly_units=("units", "mean"),
            weekly_std=("units", "std"),
            nonzero_weeks=("units", lambda s: int((s > 0).sum())),
            promo_share=("promo_share", "mean"),
            avg_price=("avg_price", "mean"),
            avg_discount=("avg_discount", "mean"),
        )
        .fillna({"weekly_std": 0, "avg_price": 0, "avg_discount": 0})
    )
    n_weeks = weekly["week_start"].nunique()
    stats["adi"] = np.where(stats["nonzero_weeks"] > 0, n_weeks / stats["nonzero_weeks"], n_weeks)
    stats["cv2"] = np.where(
        stats["avg_weekly_units"] > 0,
        (stats["weekly_std"] / stats["avg_weekly_units"]) ** 2,
        0.0,
    )
    stats["demand_pattern"] = [
        _demand_pattern(float(a), float(c)) for a, c in zip(stats["adi"], stats["cv2"])
    ]
    stats["abc_class"] = stats["product_id"].map(abc_map).fillna("C")
    stats["service_level"] = stats["abc_class"].map(SERVICE_LEVEL_BY_ABC)
    stats["annual_units"] = stats["avg_weekly_units"] * 52.0
    stats["annual_revenue"] = stats["avg_weekly_units"] * 52.0 * stats["avg_price"]

    daily_stats = (
        daily.groupby(["store_id", "product_id"], as_index=False)
        .agg(avg_daily_units=("units", "mean"), daily_std=("units", "std"))
        .fillna({"daily_std": 0})
    )
    stats = stats.merge(daily_stats, on=["store_id", "product_id"], how="left")
    stats = stats.merge(
        products[
            [
                "product_id",
                "product_name",
                "category",
                "unit_cost",
                "unit_price",
                "lead_time_days",
                "shelf_life_days",
                "ordering_cost",
                "holding_rate",
                "pack_size",
                "moq",
            ]
        ],
        on="product_id",
        how="left",
    )
    stats = stats.merge(
        stores[["store_id", "store_name", "region", "store_type", "size_factor"]],
        on="store_id",
        how="left",
    )
    stats["revenue_rank"] = stats["total_revenue"].rank(ascending=False, method="dense").astype(int)
    stats = stats.sort_values("total_revenue", ascending=False).reset_index(drop=True)

    product_summary = (
        stats.groupby(["product_id", "product_name", "category"], as_index=False)
        .agg(
            units=("total_units", "sum"),
            revenue=("total_revenue", "sum"),
            margin=("total_margin", "sum"),
            avg_weekly_units=("avg_weekly_units", "sum"),
            stores=("store_id", "nunique"),
            abc_class=("abc_class", "first"),
            demand_pattern=("demand_pattern", "first"),
        )
        .sort_values("revenue", ascending=False)
    )
    product_summary["margin_pct"] = product_summary["margin"] / product_summary["revenue"]
    product_summary["revenue_share"] = product_summary["revenue"] / product_summary["revenue"].sum()

    store_summary = (
        stats.groupby(["store_id", "store_name", "region", "store_type"], as_index=False)
        .agg(
            units=("total_units", "sum"),
            revenue=("total_revenue", "sum"),
            margin=("total_margin", "sum"),
            products=("product_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
    )
    store_summary["margin_pct"] = store_summary["margin"] / store_summary["revenue"]
    store_summary["revenue_share"] = store_summary["revenue"] / store_summary["revenue"].sum()

    return stats, product_summary, store_summary


def build_basket_summary(df: pd.DataFrame) -> pd.DataFrame:
    baskets = (
        df.groupby("transaction_id", as_index=False)
        .agg(
            date=("date", "first"),
            store_id=("store_id", "first"),
            customer_id=("customer_id", "first"),
            channel=("channel", "first"),
            items=("product_id", "nunique"),
            units=("quantity", "sum"),
            revenue=("sales_amount", "sum"),
            margin=("gross_margin", "sum"),
            promo_items=("promotion", "sum"),
        )
    )
    baskets["has_promo"] = baskets["promo_items"] > 0
    baskets["week_start"] = baskets["date"] - pd.to_timedelta(baskets["date"].dt.day_of_week, unit="D")
    return baskets


def build_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.groupby(["year_month", "month"], as_index=False)
        .agg(
            revenue=("sales_amount", "sum"),
            margin=("gross_margin", "sum"),
            units=("quantity", "sum"),
            transactions=("transaction_id", "nunique"),
        )
        .sort_values(["year_month"])
    )
    monthly["month_start"] = pd.to_datetime(monthly["year_month"] + "-01")
    monthly["margin_pct"] = monthly["margin"] / monthly["revenue"]
    monthly["aov"] = monthly["revenue"] / monthly["transactions"]
    monthly["days_covered"] = (
        df.groupby("year_month")["date"].nunique().reindex(monthly["year_month"]).to_numpy()
    )
    return monthly


def build_daily_business_summary(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            revenue=("sales_amount", "sum"),
            margin=("gross_margin", "sum"),
            units=("quantity", "sum"),
            transactions=("transaction_id", "nunique"),
        )
        .sort_values("date")
    )
    daily["day_name"] = daily["date"].dt.strftime("%a")
    daily["day_of_week"] = daily["date"].dt.day_of_week
    daily["month"] = daily["date"].dt.month
    daily["aov"] = daily["revenue"] / daily["transactions"]
    return daily


def run_preprocessing() -> dict[str, pd.DataFrame]:
    products, stores, transactions, inventory = load_raw()
    enriched = enrich_transactions(transactions, products, stores)
    daily = build_daily_grid(enriched, products, stores)
    weekly = build_weekly_panel(daily)
    series, product_summary, store_summary = build_series_summary(daily, weekly, products, stores)
    baskets = build_basket_summary(enriched)
    monthly = build_monthly_summary(enriched)
    daily_business = build_daily_business_summary(enriched)

    enriched.to_parquet(PROCESSED_DIR / "transactions_enriched.parquet", index=False)
    daily.to_parquet(PROCESSED_DIR / "daily_sales.parquet", index=False)
    weekly.to_parquet(PROCESSED_DIR / "weekly_sales.parquet", index=False)
    series.to_csv(PROCESSED_DIR / "series_summary.csv", index=False)
    product_summary.to_csv(PROCESSED_DIR / "product_summary.csv", index=False)
    store_summary.to_csv(PROCESSED_DIR / "store_summary.csv", index=False)
    baskets.to_parquet(PROCESSED_DIR / "baskets.parquet", index=False)
    monthly.to_csv(PROCESSED_DIR / "monthly_summary.csv", index=False)
    daily_business.to_csv(PROCESSED_DIR / "daily_business_summary.csv", index=False)
    inventory.to_csv(PROCESSED_DIR / "inventory_snapshot_clean.csv", index=False)

    base_kpis = {
        "revenue": float(enriched["sales_amount"].sum()),
        "gross_margin": float(enriched["gross_margin"].sum()),
        "margin_pct": float(enriched["gross_margin"].sum() / enriched["sales_amount"].sum()),
        "units": int(enriched["quantity"].sum()),
        "transactions": int(enriched["transaction_id"].nunique()),
        "customers": int(enriched["customer_id"].nunique()),
        "products": int(enriched["product_id"].nunique()),
        "stores": int(enriched["store_id"].nunique()),
        "avg_basket_value": float(baskets["revenue"].mean()),
        "avg_basket_items": float(baskets["items"].mean()),
        "multi_item_rate": float((baskets["items"] > 1).mean()),
        "date_start": str(enriched["date"].min().date()),
        "date_end": str(enriched["date"].max().date()),
        "abc_counts": {k: int(v) for k, v in product_summary["abc_class"].value_counts().items()},
        "demand_pattern_counts": {
            k: int(v) for k, v in series["demand_pattern"].value_counts().items()
        },
    }
    (PROCESSED_DIR / "base_kpis.json").write_text(json.dumps(base_kpis, indent=2), encoding="utf-8")

    print(f"Enriched line items: {len(enriched):,}")
    print(f"Daily grid rows: {len(daily):,}")
    print(f"Weekly panel rows: {len(weekly):,}")
    print(f"Store-product series: {len(series):,}")
    print(f"Revenue: ${base_kpis['revenue']:,.0f} | Gross margin: {base_kpis['margin_pct']:.1%}")
    print(f"Avg basket: ${base_kpis['avg_basket_value']:.2f} | Multi-item rate: {base_kpis['multi_item_rate']:.1%}")
    print(f"Demand patterns: {base_kpis['demand_pattern_counts']}")
    return {
        "enriched": enriched,
        "daily": daily,
        "weekly": weekly,
        "series": series,
        "products": products,
        "stores": stores,
        "baskets": baskets,
        "monthly": monthly,
        "daily_business": daily_business,
        "inventory": inventory,
    }


if __name__ == "__main__":
    run_preprocessing()
