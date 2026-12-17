"""Weekly demand forecasting with a global gradient-boosted model.

The model is deliberately global: one model learns across all store-product
series, sharing calendar, promotion and price effects while still using
store/product identifiers. A 12-week holdout is used for honest evaluation
against seasonal-naive and moving-average baselines. The final 8-week forecast
is produced recursively and is used by the inventory optimizer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from .config import FORECAST_HORIZON, MODEL_DIR, OUTPUT_DIR, PROCESSED_DIR, RANDOM_SEED, RAW_DIR
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # noqa: E402
        FORECAST_HORIZON,
        MODEL_DIR,
        OUTPUT_DIR,
        PROCESSED_DIR,
        RANDOM_SEED,
        RAW_DIR,
    )


CATEGORICAL = ["store_code", "product_code", "category_code"]
FEATURES = [
    "week_of_year",
    "month",
    "sin_annual",
    "cos_annual",
    "week_index",
    "store_code",
    "product_code",
    "category_code",
    "size_factor",
    "lead_time_days",
    "shelf_life_days",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_std_4",
    "promo_share",
    "avg_discount",
    "avg_price",
]


def _add_lag_features(weekly: pd.DataFrame) -> pd.DataFrame:
    df = weekly.sort_values(["store_id", "product_id", "week_start"]).copy()
    group = df.groupby(["store_id", "product_id"], sort=False)
    for lag in (1, 2, 4, 8, 52):
        df[f"lag_{lag}"] = group["units"].shift(lag)
    df["rolling_mean_4"] = group["units"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )
    df["rolling_mean_8"] = group["units"].transform(
        lambda s: s.shift(1).rolling(8, min_periods=1).mean()
    )
    df["rolling_std_4"] = group["units"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=2).std()
    )
    df["rolling_std_4"] = df["rolling_std_4"].fillna(0.0)
    return df


def build_model_frame(weekly: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    df = weekly.merge(
        products[["product_id", "category", "unit_price", "lead_time_days", "shelf_life_days"]],
        on="product_id",
        how="left",
    ).merge(
        stores[["store_id", "size_factor"]],
        on="store_id",
        how="left",
    )
    df = _add_lag_features(df)

    # Prices are undefined in zero-sales weeks; carry the nearest observed price
    # forward/backward, then fall back to the product list price.
    df["avg_price"] = df.groupby(["store_id", "product_id"])["avg_price"].transform(
        lambda s: s.ffill().bfill()
    )
    df["avg_price"] = df["avg_price"].fillna(df.groupby("product_id")["unit_price"].transform("median"))
    df["avg_price"] = df["avg_price"].fillna(df["unit_price"])

    for col, code in [
        ("store_id", "store_code"),
        ("product_id", "product_code"),
        ("category", "category_code"),
    ]:
        categories = sorted(df[col].dropna().unique())
        mapping = {value: i for i, value in enumerate(categories)}
        df[code] = df[col].map(mapping).astype(int)
    return df


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = actual.sum()
    mae = float(np.mean(np.abs(actual - predicted))) if len(actual) else 0.0
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2))) if len(actual) else 0.0
    wape = float(np.sum(np.abs(actual - predicted)) / denominator) if denominator > 0 else 0.0
    bias = float(np.sum(predicted - actual) / denominator) if denominator > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "wape": wape, "bias": bias, "n": int(len(actual))}


def _series_info(df: pd.DataFrame) -> dict[tuple[str, str], dict]:
    cols = [
        "store_id",
        "product_id",
        "store_code",
        "product_code",
        "category_code",
        "size_factor",
        "lead_time_days",
        "shelf_life_days",
    ]
    info = df.drop_duplicates(["store_id", "product_id"])[cols]
    return {
        (row.store_id, row.product_id): {
            "store_code": int(row.store_code),
            "product_code": int(row.product_code),
            "category_code": int(row.category_code),
            "size_factor": float(row.size_factor),
            "lead_time_days": float(row.lead_time_days),
            "shelf_life_days": float(row.shelf_life_days),
        }
        for row in info.itertuples(index=False)
    }


def recursive_forecast(
    model: HistGradientBoostingRegressor,
    history: pd.DataFrame,
    plan: pd.DataFrame,
    info: dict[tuple[str, str], dict],
    horizon: int,
) -> pd.DataFrame:
    """Forecast one week at a time, feeding predictions back as lags."""
    history = history.sort_values(["store_id", "product_id", "week_start"])
    hist = {
        (store_id, product_id): group.sort_values("week_start")["units"].astype(float).tolist()
        for (store_id, product_id), group in history.groupby(["store_id", "product_id"])
    }
    plan = plan.sort_values(["week_start", "store_id", "product_id"])
    weeks = list(pd.date_range(plan["week_start"].min(), periods=horizon, freq="7D"))
    results = []

    for week in weeks:
        week_plan = plan[plan["week_start"] == week]
        if week_plan.empty:
            continue
        rows = []
        keys = []
        for row in week_plan.itertuples(index=False):
            key = (row.store_id, row.product_id)
            units = hist[key]
            last4 = units[-4:]
            last8 = units[-8:]
            rec = {
                "week_of_year": int(row.week_of_year),
                "month": int(row.month),
                "sin_annual": float(row.sin_annual),
                "cos_annual": float(row.cos_annual),
                "week_index": int(row.week_index),
                "lag_1": units[-1],
                "lag_2": units[-2],
                "lag_4": units[-4],
                "lag_8": units[-8],
                "rolling_mean_4": float(np.mean(last4)),
                "rolling_mean_8": float(np.mean(last8)),
                "rolling_std_4": float(np.std(last4, ddof=1)) if len(last4) > 1 else 0.0,
                "promo_share": float(row.promo_share),
                "avg_discount": float(row.avg_discount),
                "avg_price": float(row.avg_price),
            }
            rec.update(info[key])
            rows.append(rec)
            keys.append(key)

        X = pd.DataFrame(rows)[FEATURES]
        preds = np.clip(model.predict(X), 0, None)
        for (store_id, product_id), pred in zip(keys, preds):
            hist[(store_id, product_id)].append(float(pred))
            results.append(
                {
                    "store_id": store_id,
                    "product_id": product_id,
                    "week_start": week,
                    "forecast_units": float(pred),
                }
            )
    return pd.DataFrame(results)


def _make_future_plan(
    df: pd.DataFrame,
    last_week: pd.Timestamp,
    horizon: int,
    product_prices: pd.Series,
) -> pd.DataFrame:
    series = df.drop_duplicates(["store_id", "product_id"])[
        [
            "store_id",
            "product_id",
            "store_code",
            "product_code",
            "category_code",
            "size_factor",
            "lead_time_days",
            "shelf_life_days",
        ]
    ]
    future_weeks = pd.date_range(last_week + pd.Timedelta(days=7), periods=horizon, freq="7D")
    plan = series.merge(pd.DataFrame({"week_start": future_weeks}), how="cross")
    plan["week_of_year"] = plan["week_start"].dt.isocalendar().week.astype(int)
    plan["month"] = plan["week_start"].dt.month
    plan["sin_annual"] = np.sin(2 * np.pi * plan["week_of_year"] / 52.0)
    plan["cos_annual"] = np.cos(2 * np.pi * plan["week_of_year"] / 52.0)
    max_index = int(df["week_index"].max())
    plan["week_index"] = max_index + ((plan["week_start"] - last_week).dt.days // 7).astype(int)

    trailing = (
        df.sort_values("week_start")
        .groupby(["store_id", "product_id"], as_index=False)
        .tail(4)
        .groupby(["store_id", "product_id"], as_index=False)
        .agg(
            promo_share=("promo_share", "mean"),
            avg_discount=("avg_discount", "mean"),
            avg_price=("avg_price", "mean"),
        )
    )
    plan = plan.merge(trailing, on=["store_id", "product_id"], how="left")
    plan["avg_price"] = plan["avg_price"].fillna(plan["product_id"].map(product_prices))
    plan["promo_share"] = plan["promo_share"].fillna(0.0)
    plan["avg_discount"] = plan["avg_discount"].fillna(0.0)
    return plan


def run_forecasting(
    weekly: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    stores: pd.DataFrame | None = None,
    series: pd.DataFrame | None = None,
    horizon: int = FORECAST_HORIZON,
    test_weeks: int = 12,
) -> dict[str, pd.DataFrame | dict]:
    if weekly is None:
        weekly = pd.read_parquet(PROCESSED_DIR / "weekly_sales.parquet")
    if products is None:
        products = pd.read_csv(RAW_DIR / "products.csv")
    if stores is None:
        stores = pd.read_csv(RAW_DIR / "stores.csv")
    if series is None:
        series = pd.read_csv(PROCESSED_DIR / "series_summary.csv")

    df = build_model_frame(weekly, products, stores)
    max_week = df["week_start"].max()
    cutoff = max_week - pd.Timedelta(weeks=test_weeks)
    train = df[df["week_start"] <= cutoff].dropna(subset=FEATURES).copy()
    test = df[df["week_start"] > cutoff].copy()

    categorical_indices = [FEATURES.index(c) for c in CATEGORICAL]
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.06,
        max_iter=450,
        max_leaf_nodes=31,
        min_samples_leaf=15,
        l2_regularization=1.0,
        categorical_features=categorical_indices,
        random_state=RANDOM_SEED,
    )
    model.fit(train[FEATURES], train["units"])

    # Honest recursive holdout: only history up to the cutoff is used.
    info = _series_info(df)
    plan_test = test[
        [
            "store_id",
            "product_id",
            "week_start",
            "week_of_year",
            "month",
            "sin_annual",
            "cos_annual",
            "week_index",
            "promo_share",
            "avg_discount",
            "avg_price",
        ]
    ].copy()
    pred_test = recursive_forecast(
        model,
        df[df["week_start"] <= cutoff],
        plan_test,
        info,
        horizon=test_weeks,
    )
    test_eval = test[
        ["store_id", "product_id", "week_start", "units", "lag_52", "rolling_mean_4", "category"]
    ].merge(pred_test, on=["store_id", "product_id", "week_start"], how="left")
    test_eval = test_eval.rename(columns={"units": "actual"})
    test_eval["forecast_units"] = test_eval["forecast_units"].fillna(0.0)

    model_metrics = _metrics(test_eval["actual"], test_eval["forecast_units"])
    naive_actual = test_eval.dropna(subset=["lag_52"])
    naive_metrics = _metrics(naive_actual["actual"], naive_actual["lag_52"])
    ma_actual = test_eval.dropna(subset=["rolling_mean_4"])
    ma_metrics = _metrics(ma_actual["actual"], ma_actual["rolling_mean_4"])

    metrics_rows = []
    for name, values in [
        ("Global gradient boosting", model_metrics),
        ("Seasonal naive (lag 52)", naive_metrics),
        ("Moving average (4 weeks)", ma_metrics),
    ]:
        metrics_rows.append({"model": name, **values})
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df["wape"] = metrics_df["wape"].clip(lower=0)

    # Accuracy by category for the model and baseline.
    by_category = []
    for category, group in test_eval.groupby("category"):
        row = {"category": category, "n": len(group)}
        for name, col in [
            ("model", "forecast_units"),
            ("seasonal_naive", "lag_52"),
            ("moving_average", "rolling_mean_4"),
        ]:
            valid = group.dropna(subset=[col])
            row[f"{name}_wape"] = _metrics(valid["actual"], valid[col])["wape"]
        by_category.append(row)
    by_category_df = pd.DataFrame(by_category).sort_values("model_wape")

    # Residual spread for prediction intervals. Pool across series when a
    # series has too few holdout points.
    test_eval["residual"] = test_eval["actual"] - test_eval["forecast_units"]
    global_sigma = float(test_eval["residual"].std(ddof=1))
    sigma_by_series = (
        test_eval.groupby(["store_id", "product_id"])["residual"].std(ddof=1).rename("sigma").reset_index()
    )
    sigma_by_series["sigma"] = sigma_by_series["sigma"].fillna(global_sigma)

    # Future plan uses recent promotion/price run-rates.
    product_prices = products.set_index("product_id")["unit_price"]
    last_week = df["week_start"].max()
    plan_future = _make_future_plan(df, last_week, horizon, product_prices)
    pred_future = recursive_forecast(
        model,
        df,
        plan_future,
        info,
        horizon=horizon,
    )
    future = pred_future.merge(
        plan_future[
            [
                "store_id",
                "product_id",
                "week_start",
                "promo_share",
                "avg_discount",
                "avg_price",
            ]
        ],
        on=["store_id", "product_id", "week_start"],
        how="left",
    )
    future = future.merge(sigma_by_series, on=["store_id", "product_id"], how="left")
    future["sigma"] = future["sigma"].fillna(global_sigma)
    future["lower_80"] = np.clip(future["forecast_units"] - 1.2816 * future["sigma"], 0, None)
    future["upper_80"] = future["forecast_units"] + 1.2816 * future["sigma"]
    future["is_future"] = True

    test_eval["sigma"] = test_eval["residual"].abs()
    test_eval["lower_80"] = np.clip(test_eval["forecast_units"] - 1.2816 * global_sigma, 0, None)
    test_eval["upper_80"] = test_eval["forecast_units"] + 1.2816 * global_sigma
    test_eval["is_future"] = False

    # Add ABC and demand-pattern labels to future forecast for inventory.
    labels = series[["store_id", "product_id", "abc_class", "demand_pattern"]]
    future = future.merge(labels, on=["store_id", "product_id"], how="left")
    test_eval = test_eval.merge(labels, on=["store_id", "product_id"], how="left")

    metrics_df.to_csv(OUTPUT_DIR / "forecast_metrics.csv", index=False)
    by_category_df.to_csv(OUTPUT_DIR / "forecast_accuracy_by_category.csv", index=False)
    test_eval.to_csv(OUTPUT_DIR / "forecast_test.csv", index=False)
    future.to_csv(OUTPUT_DIR / "forecast_future.csv", index=False)
    pd.concat([test_eval, future], ignore_index=True).to_csv(
        OUTPUT_DIR / "forecast_weekly.csv", index=False
    )

    improvement = (
        (naive_metrics["wape"] - model_metrics["wape"]) / naive_metrics["wape"]
        if naive_metrics["wape"] > 0
        else 0.0
    )
    kpis = {
        "model": "HistGradientBoostingRegressor (Poisson)",
        "test_weeks": test_weeks,
        "horizon_weeks": horizon,
        "train_rows": int(len(train)),
        "test_rows": int(len(test_eval)),
        "model_wape": float(model_metrics["wape"]),
        "naive_wape": float(naive_metrics["wape"]),
        "moving_average_wape": float(ma_metrics["wape"]),
        "model_mae": float(model_metrics["mae"]),
        "model_rmse": float(model_metrics["rmse"]),
        "model_bias": float(model_metrics["bias"]),
        "wape_improvement_vs_naive": float(improvement),
        "forecast_units_next_8_weeks": float(future["forecast_units"].sum()),
        "forecast_revenue_next_8_weeks": float(
            (future["forecast_units"] * future["avg_price"]).sum()
        ),
        "forecast_start": str(future["week_start"].min().date()),
        "forecast_end": str(future["week_start"].max().date()),
    }
    (OUTPUT_DIR / "forecast_kpis.json").write_text(json.dumps(kpis, indent=2), encoding="utf-8")

    # Persist the fitted model for reproducibility.
    import joblib

    joblib.dump(
        {"model": model, "features": FEATURES, "info": info, "sigma": global_sigma},
        MODEL_DIR / "demand_forecaster.joblib",
    )

    print(
        f"Forecast model WAPE: {model_metrics['wape']:.1%} | "
        f"Seasonal naive: {naive_metrics['wape']:.1%} | "
        f"MA4: {ma_metrics['wape']:.1%}"
    )
    print(f"Improvement vs seasonal naive: {improvement:.1%}")
    print(
        f"Next {horizon} weeks: {kpis['forecast_units_next_8_weeks']:,.0f} units | "
        f"${kpis['forecast_revenue_next_8_weeks']:,.0f} revenue"
    )
    return {
        "metrics": metrics_df,
        "by_category": by_category_df,
        "test": test_eval,
        "future": future,
        "kpis": kpis,
        "model": model,
    }


if __name__ == "__main__":
    run_forecasting()
