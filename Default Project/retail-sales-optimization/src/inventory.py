"""Inventory policy design and backtest.

Two things happen here:

1. Forward-looking recommendations use the 8-week demand forecast, lead time,
   demand variability and an ABC-dependent service level to calculate safety
   stock, reorder point, order-up-to level and an economic order quantity.
2. A 52-week out-of-sample backtest compares the current "days-of-cover" policy
   with the recommended policy on the same realised demand. This avoids claiming
   savings from a formula alone; the comparison is simulated day by day.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

try:
    from .config import (
        END_DATE,
        FORECAST_HORIZON,
        OUTPUT_DIR,
        PROCESSED_DIR,
        RAW_DIR,
        REVIEW_PERIOD_DAYS,
        SERVICE_LEVEL_BY_ABC,
        STOCKOUT_PENALTY_RATE,
    )
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # noqa: E402
        END_DATE,
        FORECAST_HORIZON,
        OUTPUT_DIR,
        PROCESSED_DIR,
        RAW_DIR,
        REVIEW_PERIOD_DAYS,
        SERVICE_LEVEL_BY_ABC,
        STOCKOUT_PENALTY_RATE,
    )


def _round_to_pack(value: float, pack_size: int) -> int:
    if value <= 0:
        return 0
    return int(np.ceil(value / pack_size) * pack_size)


def build_recommendations(
    series: pd.DataFrame,
    forecast: pd.DataFrame,
    inventory: pd.DataFrame,
    horizon_weeks: int = FORECAST_HORIZON,
) -> pd.DataFrame:
    future = (
        forecast.groupby(["store_id", "product_id"], as_index=False)
        .agg(
            forecast_8w_units=("forecast_units", "sum"),
            forecast_weekly_mean=("forecast_units", "mean"),
            forecast_weekly_sigma=("sigma", "mean"),
            forecast_avg_price=("avg_price", "mean"),
        )
    )
    df = series.merge(future, on=["store_id", "product_id"], how="left")
    df = df.merge(
        inventory[
            [
                "store_id",
                "product_id",
                "on_hand_units",
                "in_transit_units",
                "current_rop",
                "current_order_up_to",
                "current_order_qty",
                "last_order_date",
            ]
        ],
        on=["store_id", "product_id"],
        how="left",
    )
    df[["forecast_8w_units", "forecast_weekly_mean", "forecast_weekly_sigma", "forecast_avg_price"]] = df[
        ["forecast_8w_units", "forecast_weekly_mean", "forecast_weekly_sigma", "forecast_avg_price"]
    ].fillna(0.0)
    df[["on_hand_units", "in_transit_units", "current_rop", "current_order_up_to", "current_order_qty"]] = df[
        ["on_hand_units", "in_transit_units", "current_rop", "current_order_up_to", "current_order_qty"]
    ].fillna(0.0)

    df["mean_daily_forecast"] = df["forecast_8w_units"] / (horizon_weeks * 7.0)
    df["sigma_daily"] = np.maximum(
        df["daily_std"].fillna(0.0),
        df["forecast_weekly_sigma"].fillna(0.0) / np.sqrt(7.0),
    )
    df["z_value"] = df["service_level"].map(lambda p: float(norm.ppf(p)))
    df["lead_time_days"] = df["lead_time_days"].astype(float)
    df["review_period_days"] = REVIEW_PERIOD_DAYS

    df["safety_stock"] = (
        df["z_value"] * df["sigma_daily"] * np.sqrt(df["lead_time_days"] + df["review_period_days"])
    )
    df["reorder_point"] = (
        df["mean_daily_forecast"] * df["lead_time_days"]
        + df["z_value"] * df["sigma_daily"] * np.sqrt(df["lead_time_days"])
    )
    df["order_up_to"] = (
        df["mean_daily_forecast"] * (df["lead_time_days"] + df["review_period_days"])
        + df["safety_stock"]
    )
    df["annual_demand_forecast"] = df["mean_daily_forecast"] * 365.0
    df["eoq"] = np.sqrt(
        np.maximum(
            2.0 * df["annual_demand_forecast"] * df["ordering_cost"]
            / np.maximum(df["unit_cost"] * df["holding_rate"], 0.01),
            0.0,
        )
    )
    # Pure EOQ can imply many months of cover. Cap it by shelf life and a
    # practical 45-day ceiling so the recommendation is operationally usable.
    df["max_order_cover_days"] = np.minimum(45.0, np.maximum(7.0, df["shelf_life_days"] * 0.5))
    df["eoq_capped"] = np.minimum(df["eoq"], df["mean_daily_forecast"] * df["max_order_cover_days"])
    df["eoq_order_qty"] = [
        _round_to_pack(max(float(eoq), float(moq)), int(pack))
        for eoq, moq, pack in zip(df["eoq_capped"], df["moq"], df["pack_size"])
    ]

    df["inventory_position"] = df["on_hand_units"] + df["in_transit_units"]
    df["days_of_supply"] = np.where(
        df["mean_daily_forecast"] > 0, df["on_hand_units"] / df["mean_daily_forecast"], 999.0
    )
    # (R, Q) policy: when the inventory position hits the reorder point, order
    # the economic order quantity (constrained by MOQ and case pack).
    df["recommended_order_qty"] = 0
    order_mask = df["inventory_position"] <= df["reorder_point"]
    df.loc[order_mask, "recommended_order_qty"] = df.loc[order_mask, "eoq_order_qty"]
    df["recommended_order_qty"] = df["recommended_order_qty"].astype(int)
    df["recommended_order_value"] = df["recommended_order_qty"] * df["unit_cost"]
    df["inventory_value"] = df["on_hand_units"] * df["unit_cost"]
    df["excess_units"] = np.maximum(df["on_hand_units"] - df["order_up_to"], 0.0)
    df["excess_value"] = df["excess_units"] * df["unit_cost"]

    lead = np.maximum(df["lead_time_days"], 1.0)
    denominator = df["sigma_daily"] * np.sqrt(lead)
    df["stockout_risk"] = np.where(
        denominator > 0,
        1.0 - norm.cdf((df["inventory_position"] - df["mean_daily_forecast"] * lead) / denominator),
        np.where(df["inventory_position"] < df["mean_daily_forecast"] * lead, 1.0, 0.0),
    )
    df["stockout_risk"] = df["stockout_risk"].clip(0, 1)

    def action(row: pd.Series) -> str:
        if row["recommended_order_qty"] > 0:
            return "Order now"
        if row["excess_units"] > 0 or row["days_of_supply"] > 45:
            return "Overstock"
        if row["stockout_risk"] > 0.25:
            return "Watch"
        return "Healthy"

    df["action"] = df.apply(action, axis=1)
    priority = {"Order now": 1, "Watch": 2, "Overstock": 3, "Healthy": 4}
    df["action_priority"] = df["action"].map(priority)
    df["forecast_8w_revenue"] = df["forecast_8w_units"] * df["forecast_avg_price"]

    df = df.sort_values(
        ["action_priority", "stockout_risk", "recommended_order_value"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    return df


def _simulate_series(
    demand: np.ndarray,
    rop: float,
    order_up_to: float,
    lead_time: int,
    review_period: int,
    start_on_hand: float,
    unit_cost: float,
    unit_price: float,
    holding_rate: float,
    ordering_cost: float,
    moq: int,
    pack_size: int,
    fixed_order_qty: float | None = None,
) -> dict[str, float]:
    on_hand = float(start_on_hand)
    pipeline: dict[int, float] = {}
    holding_cost = 0.0
    ordering_cost_total = 0.0
    stockout_cost = 0.0
    fulfilled_total = 0.0
    demand_total = 0.0
    inventory_value_sum = 0.0
    lost_units = 0.0
    orders = 0
    stockout_days = 0

    for day, daily_demand in enumerate(demand):
        # Receive any orders due today.
        if day in pipeline:
            on_hand += pipeline.pop(day)

        fulfilled = min(on_hand, float(daily_demand))
        lost = float(daily_demand) - fulfilled
        on_hand -= fulfilled
        fulfilled_total += fulfilled
        demand_total += float(daily_demand)
        lost_units += lost
        if lost > 0:
            stockout_days += 1
        stockout_cost += lost * max(unit_price - unit_cost, 0.0) + lost * STOCKOUT_PENALTY_RATE
        holding_cost += on_hand * unit_cost * holding_rate / 365.0
        inventory_value_sum += on_hand * unit_cost

        if day % review_period == 0:
            inventory_position = on_hand + sum(pipeline.values())
            if inventory_position <= rop:
                if fixed_order_qty is None:
                    quantity = max(moq, _round_to_pack(order_up_to - inventory_position, pack_size))
                else:
                    quantity = max(moq, _round_to_pack(fixed_order_qty, pack_size))
                if quantity > 0:
                    arrival = day + lead_time
                    pipeline[arrival] = pipeline.get(arrival, 0.0) + quantity
                    orders += 1
                    ordering_cost_total += ordering_cost

    n_days = max(len(demand), 1)
    return {
        "demand_units": demand_total,
        "fulfilled_units": fulfilled_total,
        "lost_units": lost_units,
        "fill_rate": fulfilled_total / demand_total if demand_total > 0 else 1.0,
        "avg_on_hand_units": inventory_value_sum / unit_cost / n_days if unit_cost > 0 else 0.0,
        "avg_inventory_value": inventory_value_sum / n_days,
        "holding_cost": holding_cost,
        "ordering_cost": ordering_cost_total,
        "stockout_cost": stockout_cost,
        "total_cost": holding_cost + ordering_cost_total + stockout_cost,
        "orders": orders,
        "stockout_days": stockout_days,
    }


def backtest_policies(
    daily: pd.DataFrame,
    series: pd.DataFrame,
    products: pd.DataFrame,
    stores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dates = pd.date_range(pd.Timestamp(daily["date"].min()), pd.Timestamp(daily["date"].max()), freq="D")
    split_index = 364  # first 52 weeks estimate, last 52 weeks test
    estimate_end = dates[split_index - 1]
    simulation_start = dates[split_index]

    estimate = daily[daily["date"] <= estimate_end]
    simulation = daily[daily["date"] >= simulation_start]
    est_mean = estimate.groupby(["store_id", "product_id"])["units"].mean().rename("est_mean_daily")
    est_std = estimate.groupby(["store_id", "product_id"])["units"].std().fillna(0).rename("est_std_daily")
    stats = pd.concat([est_mean, est_std], axis=1).reset_index()
    df = series.merge(stats, on=["store_id", "product_id"], how="left").fillna(
        {"est_mean_daily": 0.0, "est_std_daily": 0.0}
    )

    demand_pivot = (
        simulation.pivot_table(index="date", columns=["store_id", "product_id"], values="units", aggfunc="sum")
        .fillna(0.0)
        .sort_index()
    )

    rows = []
    for row in df.itertuples(index=False):
        key = (row.store_id, row.product_id)
        if key not in demand_pivot.columns:
            continue
        demand = demand_pivot[key].to_numpy(dtype=float)
        mean_daily = float(row.est_mean_daily)
        sigma_daily = float(row.est_std_daily)
        lead = int(row.lead_time_days)
        z = float(norm.ppf(row.service_level))
        moq = int(row.moq)
        pack = int(row.pack_size)

        # Current policy: simple days-of-cover rules, no explicit safety stock.
        current_rop = mean_daily * 10.0
        current_s = mean_daily * 28.0
        current_q = max(moq, _round_to_pack(mean_daily * 14.0, pack))
        current = _simulate_series(
            demand,
            current_rop,
            current_s,
            lead,
            REVIEW_PERIOD_DAYS,
            start_on_hand=current_s,
            unit_cost=float(row.unit_cost),
            unit_price=float(row.unit_price),
            holding_rate=float(row.holding_rate),
            ordering_cost=float(row.ordering_cost),
            moq=moq,
            pack_size=pack,
            fixed_order_qty=current_q,
        )

        # Recommended policy: lead-time demand + safety stock, EOQ order size.
        opt_rop = mean_daily * lead + z * sigma_daily * np.sqrt(lead)
        opt_s = mean_daily * (lead + REVIEW_PERIOD_DAYS) + z * sigma_daily * np.sqrt(
            lead + REVIEW_PERIOD_DAYS
        )
        annual_demand = mean_daily * 365.0
        eoq = np.sqrt(
            2.0 * annual_demand * float(row.ordering_cost)
            / max(float(row.unit_cost) * float(row.holding_rate), 0.01)
        )
        max_cover = min(45.0, max(7.0, float(row.shelf_life_days) * 0.5))
        eoq = min(eoq, mean_daily * max_cover)
        opt_q = max(moq, _round_to_pack(eoq, pack))
        optimized = _simulate_series(
            demand,
            opt_rop,
            opt_s,
            lead,
            REVIEW_PERIOD_DAYS,
            start_on_hand=opt_s,
            unit_cost=float(row.unit_cost),
            unit_price=float(row.unit_price),
            holding_rate=float(row.holding_rate),
            ordering_cost=float(row.ordering_cost),
            moq=moq,
            pack_size=pack,
            fixed_order_qty=opt_q,
        )

        rows.append(
            {
                "store_id": row.store_id,
                "store_name": row.store_name,
                "product_id": row.product_id,
                "product_name": row.product_name,
                "category": row.category,
                "abc_class": row.abc_class,
                "demand_pattern": row.demand_pattern,
                "lead_time_days": lead,
                "service_level": row.service_level,
                "current_rop": current_rop,
                "current_order_up_to": current_s,
                "current_order_qty": current_q,
                "recommended_rop": opt_rop,
                "recommended_order_up_to": opt_s,
                "recommended_order_qty": opt_q,
                "max_order_cover_days": max_cover,
                **{f"current_{k}": v for k, v in current.items()},
                **{f"optimized_{k}": v for k, v in optimized.items()},
                "cost_saving": current["total_cost"] - optimized["total_cost"],
                "inventory_value_change": optimized["avg_inventory_value"] - current["avg_inventory_value"],
                "fill_rate_change": optimized["fill_rate"] - current["fill_rate"],
            }
        )

    detail = pd.DataFrame(rows)
    comparison = pd.DataFrame(
        [
            {
                "policy": "Current (10-day ROP, 28-day cover)",
                "avg_inventory_value": detail["current_avg_inventory_value"].sum(),
                "fill_rate": detail["current_fulfilled_units"].sum()
                / max(detail["current_demand_units"].sum(), 1),
                "holding_cost": detail["current_holding_cost"].sum(),
                "ordering_cost": detail["current_ordering_cost"].sum(),
                "stockout_cost": detail["current_stockout_cost"].sum(),
                "total_cost": detail["current_total_cost"].sum(),
                "lost_units": detail["current_lost_units"].sum(),
                "orders": detail["current_orders"].sum(),
                "stockout_days": detail["current_stockout_days"].sum(),
            },
            {
                "policy": "Recommended (lead-time ROP + safety stock)",
                "avg_inventory_value": detail["optimized_avg_inventory_value"].sum(),
                "fill_rate": detail["optimized_fulfilled_units"].sum()
                / max(detail["optimized_demand_units"].sum(), 1),
                "holding_cost": detail["optimized_holding_cost"].sum(),
                "ordering_cost": detail["optimized_ordering_cost"].sum(),
                "stockout_cost": detail["optimized_stockout_cost"].sum(),
                "total_cost": detail["optimized_total_cost"].sum(),
                "lost_units": detail["optimized_lost_units"].sum(),
                "orders": detail["optimized_orders"].sum(),
                "stockout_days": detail["optimized_stockout_days"].sum(),
            },
        ]
    )
    current_row = comparison.iloc[0]
    optimized_row = comparison.iloc[1]
    kpis = {
        "simulation_start": str(simulation_start.date()),
        "simulation_end": str(pd.Timestamp(END_DATE).date()),
        "current_inventory_value": float(current_row["avg_inventory_value"]),
        "optimized_inventory_value": float(optimized_row["avg_inventory_value"]),
        "inventory_value_change_pct": float(
            (optimized_row["avg_inventory_value"] - current_row["avg_inventory_value"])
            / current_row["avg_inventory_value"]
        )
        if current_row["avg_inventory_value"]
        else 0.0,
        "current_fill_rate": float(current_row["fill_rate"]),
        "optimized_fill_rate": float(optimized_row["fill_rate"]),
        "fill_rate_gain_pp": float((optimized_row["fill_rate"] - current_row["fill_rate"]) * 100),
        "current_total_cost": float(current_row["total_cost"]),
        "optimized_total_cost": float(optimized_row["total_cost"]),
        "total_cost_saving": float(current_row["total_cost"] - optimized_row["total_cost"]),
        "total_cost_saving_pct": float(
            (current_row["total_cost"] - optimized_row["total_cost"]) / current_row["total_cost"]
        )
        if current_row["total_cost"]
        else 0.0,
        "lost_units_current": float(current_row["lost_units"]),
        "lost_units_optimized": float(optimized_row["lost_units"]),
        "stockout_days_current": int(current_row["stockout_days"]),
        "stockout_days_optimized": int(optimized_row["stockout_days"]),
    }
    return detail, comparison, kpis


def run_inventory(
    series: pd.DataFrame | None = None,
    forecast: pd.DataFrame | None = None,
    inventory: pd.DataFrame | None = None,
    daily: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    stores: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame | dict]:
    if series is None:
        series = pd.read_csv(PROCESSED_DIR / "series_summary.csv")
    if forecast is None:
        forecast = pd.read_csv(OUTPUT_DIR / "forecast_future.csv", parse_dates=["week_start"])
    if inventory is None:
        inventory = pd.read_csv(PROCESSED_DIR / "inventory_snapshot_clean.csv", parse_dates=["last_order_date"])
    if daily is None:
        daily = pd.read_parquet(PROCESSED_DIR / "daily_sales.parquet")
    if products is None:
        products = pd.read_csv(RAW_DIR / "products.csv")
    if stores is None:
        stores = pd.read_csv(RAW_DIR / "stores.csv")

    recommendations = build_recommendations(series, forecast, inventory)
    detail, comparison, kpis = backtest_policies(daily, series, products, stores)

    recommendations.to_csv(OUTPUT_DIR / "inventory_recommendations.csv", index=False)
    detail.to_csv(OUTPUT_DIR / "inventory_simulation_detail.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "inventory_policy_comparison.csv", index=False)

    kpis.update(
        {
            "order_now_count": int((recommendations["action"] == "Order now").sum()),
            "overstock_count": int((recommendations["action"] == "Overstock").sum()),
            "watch_count": int((recommendations["action"] == "Watch").sum()),
            "healthy_count": int((recommendations["action"] == "Healthy").sum()),
            "recommended_order_value": float(recommendations["recommended_order_value"].sum()),
            "excess_inventory_value": float(recommendations["excess_value"].sum()),
            "recommended_order_units": int(recommendations["recommended_order_qty"].sum()),
            "avg_days_of_supply": float(recommendations["days_of_supply"].replace(999, np.nan).mean()),
            "abc_inventory_value": {
                k: float(v) for k, v in recommendations.groupby("abc_class")["inventory_value"].sum().items()
            },
            "action_counts": {
                k: int(v) for k, v in recommendations["action"].value_counts().items()
            },
        }
    )
    (OUTPUT_DIR / "inventory_kpis.json").write_text(json.dumps(kpis, indent=2), encoding="utf-8")

    print(
        f"Inventory backtest: fill rate {kpis['current_fill_rate']:.1%} -> "
        f"{kpis['optimized_fill_rate']:.1%} | "
        f"cost saving ${kpis['total_cost_saving']:,.0f} ({kpis['total_cost_saving_pct']:.1%})"
    )
    print(
        f"Actions: {kpis['action_counts']} | "
        f"Recommended order value ${kpis['recommended_order_value']:,.0f}"
    )
    return {
        "recommendations": recommendations,
        "detail": detail,
        "comparison": comparison,
        "kpis": kpis,
    }


if __name__ == "__main__":
    run_inventory()
