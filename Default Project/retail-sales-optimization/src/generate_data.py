"""Generate a realistic synthetic retail dataset.

The generator deliberately builds *baskets*, not independent line items. This
creates the cross-product affinities that market-basket analysis is supposed to
discover (coffee + filters, chips + salsa, pasta + sauce, shampoo + conditioner,
and so on). Demand also contains day-of-week, season, promotion and store effects
so that the forecasting and inventory modules have signal to learn.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:  # works both as `python -m src.generate_data` and direct execution
    from .config import END_DATE, RAW_DIR, RANDOM_SEED, START_DATE
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import END_DATE, RAW_DIR, RANDOM_SEED, START_DATE


# ---------------------------------------------------------------------------
# Master data
# ---------------------------------------------------------------------------
# (product_id, name, category, unit_cost, unit_price, lead_time_days,
#  shelf_life_days, ordering_cost, holding_rate, pack_size, moq)
PRODUCT_SPECS = [
    ("P001", "Arabica Coffee Beans 500g", "Coffee & Tea", 8.20, 13.99, 7, 365, 45, 0.22, 6, 12),
    ("P002", "Ground Coffee 250g", "Coffee & Tea", 4.10, 7.49, 5, 240, 40, 0.22, 6, 12),
    ("P003", "Decaf Coffee 250g", "Coffee & Tea", 4.30, 7.99, 5, 240, 40, 0.22, 6, 12),
    ("P004", "Green Tea 40 Bags", "Coffee & Tea", 2.20, 4.49, 6, 540, 35, 0.20, 8, 16),
    ("P005", "Black Tea 80 Bags", "Coffee & Tea", 2.80, 5.49, 6, 540, 35, 0.20, 8, 16),
    ("P006", "Coffee Filters 100ct", "Coffee & Tea", 1.10, 2.99, 4, 730, 30, 0.18, 12, 24),

    ("P007", "Oat Cereal 750g", "Breakfast", 2.50, 4.99, 5, 270, 35, 0.20, 6, 12),
    ("P008", "Honey Granola 400g", "Breakfast", 2.90, 5.99, 5, 210, 35, 0.20, 6, 12),
    ("P009", "Pancake Mix 500g", "Breakfast", 1.80, 3.99, 6, 300, 30, 0.18, 8, 16),
    ("P010", "Maple Syrup 250ml", "Breakfast", 3.20, 6.49, 7, 540, 35, 0.18, 6, 12),
    ("P011", "Peanut Butter 500g", "Breakfast", 2.40, 4.99, 6, 365, 30, 0.18, 6, 12),
    ("P012", "Strawberry Jam 340g", "Breakfast", 1.90, 3.99, 6, 365, 30, 0.18, 6, 12),

    ("P013", "Potato Chips 200g", "Snacks", 1.30, 3.49, 4, 180, 30, 0.25, 12, 24),
    ("P014", "Tortilla Chips 300g", "Snacks", 1.60, 3.99, 4, 180, 30, 0.25, 12, 24),
    ("P015", "Tomato Salsa 400g", "Snacks", 1.50, 3.79, 5, 120, 30, 0.22, 8, 16),
    ("P016", "Chocolate Bar 100g", "Snacks", 0.85, 2.29, 4, 240, 30, 0.25, 24, 48),
    ("P017", "Butter Cookies 200g", "Snacks", 1.20, 2.99, 5, 180, 30, 0.22, 12, 24),
    ("P018", "Pretzels 250g", "Snacks", 1.10, 2.79, 4, 180, 30, 0.25, 12, 24),
    ("P019", "Mixed Nuts 300g", "Snacks", 3.40, 6.99, 6, 210, 35, 0.22, 8, 16),
    ("P020", "Microwave Popcorn 3pk", "Snacks", 1.10, 2.99, 4, 270, 30, 0.22, 12, 24),

    ("P021", "Cola 2L", "Beverages", 1.20, 2.99, 3, 180, 25, 0.20, 12, 24),
    ("P022", "Sparkling Water 6pk", "Beverages", 2.10, 4.99, 4, 270, 30, 0.20, 6, 12),
    ("P023", "Orange Juice 1L", "Beverages", 1.70, 3.99, 3, 21, 30, 0.28, 6, 12),
    ("P024", "Almond Milk 1L", "Beverages", 1.90, 4.29, 4, 30, 30, 0.28, 6, 12),
    ("P025", "Energy Drink 500ml", "Beverages", 1.20, 2.99, 3, 270, 25, 0.20, 12, 24),
    ("P026", "Bottled Water 6pk", "Beverages", 1.30, 3.49, 3, 365, 25, 0.20, 8, 16),
    ("P027", "Iced Tea 1.5L", "Beverages", 1.40, 3.29, 3, 120, 25, 0.22, 6, 12),

    ("P028", "Penne Pasta 500g", "Pantry", 0.90, 2.29, 5, 540, 25, 0.18, 12, 24),
    ("P029", "Pasta Sauce 680g", "Pantry", 1.40, 3.49, 5, 365, 25, 0.18, 12, 24),
    ("P030", "Basmati Rice 1kg", "Pantry", 2.60, 5.49, 7, 540, 30, 0.18, 6, 12),
    ("P031", "Canned Beans 400g", "Pantry", 0.70, 1.79, 6, 730, 25, 0.18, 12, 24),
    ("P032", "Olive Oil 500ml", "Pantry", 4.50, 8.99, 8, 540, 35, 0.18, 6, 12),
    ("P033", "Canned Tomatoes 400g", "Pantry", 0.80, 1.99, 6, 730, 25, 0.18, 12, 24),
    ("P034", "Tomato Soup 400g", "Pantry", 1.00, 2.49, 6, 540, 25, 0.18, 12, 24),
    ("P035", "Instant Noodles 5pk", "Pantry", 1.30, 3.29, 5, 300, 25, 0.18, 8, 16),

    ("P036", "Shampoo 400ml", "Personal Care", 2.80, 6.49, 7, 730, 40, 0.20, 6, 12),
    ("P037", "Conditioner 400ml", "Personal Care", 2.90, 6.79, 7, 730, 40, 0.20, 6, 12),
    ("P038", "Body Wash 500ml", "Personal Care", 3.10, 7.49, 7, 730, 40, 0.20, 6, 12),
    ("P039", "Toothpaste 100ml", "Personal Care", 1.40, 3.49, 6, 540, 30, 0.18, 12, 24),
    ("P040", "Toothbrush 2pk", "Personal Care", 1.20, 3.29, 6, 730, 30, 0.18, 12, 24),
    ("P041", "Hand Soap 300ml", "Personal Care", 1.60, 3.99, 6, 730, 30, 0.18, 12, 24),

    ("P042", "Dish Soap 500ml", "Household", 1.50, 3.79, 7, 730, 35, 0.18, 8, 16),
    ("P043", "Laundry Detergent 2L", "Household", 5.20, 10.99, 8, 730, 45, 0.18, 4, 8),
    ("P044", "Paper Towels 6pk", "Household", 3.80, 7.99, 7, 730, 40, 0.20, 6, 12),
    ("P045", "Trash Bags 40ct", "Household", 3.00, 6.49, 7, 730, 35, 0.20, 8, 16),
]

STORE_SPECS = [
    ("S01", "Downtown Flagship", "Northeast", "Urban", 1.35, 1.05),
    ("S02", "Riverside Plaza", "Midwest", "Suburban", 1.10, 0.99),
    ("S03", "Sunset Boulevard", "West", "Urban", 1.20, 1.07),
    ("S04", "Oakwood Center", "South", "Suburban", 0.95, 0.97),
    ("S05", "Northgate Mall", "Northeast", "Mall", 1.05, 1.03),
    ("S06", "Lakeview Market", "Midwest", "Suburban", 0.90, 0.98),
    ("S07", "Harbor Point", "West", "Urban", 1.15, 1.06),
    ("S08", "Greenfield Commons", "South", "Suburban", 0.85, 0.96),
]

# Basket themes. Each tuple is (product_id, inclusion_probability).
THEMES = {
    "coffee_break": [("P001", 0.55), ("P002", 0.35), ("P006", 0.48), ("P024", 0.25), ("P017", 0.20)],
    "italian_dinner": [("P028", 0.58), ("P029", 0.58), ("P032", 0.28), ("P033", 0.35), ("P034", 0.18)],
    "movie_night": [("P013", 0.58), ("P014", 0.45), ("P015", 0.42), ("P021", 0.52), ("P020", 0.30)],
    "breakfast": [("P007", 0.55), ("P012", 0.35), ("P024", 0.35), ("P010", 0.25), ("P011", 0.25)],
    "cleaning": [("P042", 0.45), ("P043", 0.45), ("P044", 0.42), ("P045", 0.38)],
    "personal_care": [("P036", 0.45), ("P037", 0.45), ("P038", 0.35), ("P041", 0.30)],
    "tea_time": [("P004", 0.52), ("P005", 0.35), ("P017", 0.38), ("P019", 0.24)],
    "taco_night": [("P014", 0.58), ("P015", 0.52), ("P031", 0.35), ("P021", 0.42)],
    "pasta_quick": [("P028", 0.52), ("P029", 0.52), ("P034", 0.25), ("P035", 0.30)],
    "hydration": [("P022", 0.45), ("P026", 0.45), ("P023", 0.30), ("P025", 0.25)],
    "oral_care": [("P039", 0.55), ("P040", 0.52)],
    "pantry_stock": [("P030", 0.45), ("P031", 0.40), ("P033", 0.40), ("P032", 0.25)],
}

THEME_BASE_WEIGHTS = {
    "coffee_break": 0.11,
    "italian_dinner": 0.11,
    "movie_night": 0.12,
    "breakfast": 0.10,
    "cleaning": 0.08,
    "personal_care": 0.08,
    "tea_time": 0.07,
    "taco_night": 0.07,
    "pasta_quick": 0.07,
    "hydration": 0.10,
    "oral_care": 0.05,
    "pantry_stock": 0.04,
}

# Monthly multipliers (Jan..Dec) for themes. Winter is coffee/tea/soup weather;
# summer is hydration and taco night.
THEME_SEASONALITY = {
    "coffee_break": [1.28, 1.22, 1.14, 1.04, 0.94, 0.84, 0.80, 0.85, 0.96, 1.10, 1.25, 1.36],
    "italian_dinner": [1.10, 1.05, 1.00, 1.00, 1.00, 0.95, 0.95, 0.95, 1.00, 1.05, 1.10, 1.15],
    "movie_night": [1.00, 0.95, 0.95, 0.95, 0.95, 1.00, 1.05, 1.05, 1.00, 1.10, 1.25, 1.35],
    "breakfast": [1.00, 1.00, 1.02, 1.02, 1.00, 0.98, 0.98, 0.98, 1.00, 1.00, 1.02, 1.04],
    "cleaning": [1.06, 1.00, 1.04, 1.06, 1.00, 0.98, 0.95, 0.95, 1.00, 1.05, 1.10, 1.16],
    "personal_care": [1.00, 1.00, 1.00, 1.02, 1.02, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.02],
    "tea_time": [1.24, 1.18, 1.10, 1.00, 0.90, 0.84, 0.82, 0.86, 0.96, 1.08, 1.20, 1.30],
    "taco_night": [0.95, 1.00, 1.05, 1.10, 1.18, 1.22, 1.20, 1.15, 1.05, 1.00, 0.95, 0.90],
    "pasta_quick": [1.10, 1.05, 1.00, 1.00, 0.95, 0.95, 0.95, 0.95, 1.00, 1.05, 1.10, 1.15],
    "hydration": [0.78, 0.82, 0.92, 1.05, 1.22, 1.42, 1.52, 1.46, 1.20, 0.95, 0.80, 0.74],
    "oral_care": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    "pantry_stock": [1.02, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.02, 1.05, 1.08],
}

# Category-level holiday lift applied to item inclusion probabilities.
CATEGORY_HOLIDAY_LIFT = {
    "Coffee & Tea": 1.10,
    "Breakfast": 1.05,
    "Snacks": 1.22,
    "Beverages": 1.12,
    "Pantry": 1.08,
    "Personal Care": 1.02,
    "Household": 1.04,
}


def _build_master_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    products = pd.DataFrame(
        PRODUCT_SPECS,
        columns=[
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
        ],
    )
    stores = pd.DataFrame(
        STORE_SPECS,
        columns=["store_id", "store_name", "region", "store_type", "size_factor", "price_factor"],
    )
    return products, stores


def _date_weights(dates: pd.DatetimeIndex) -> np.ndarray:
    """Relative probability of a transaction occurring on each date."""
    dow = dates.day_of_week.to_numpy()
    dow_factor = np.array([1.00, 0.88, 0.90, 0.96, 1.06, 1.24, 1.18])[dow]
    month = dates.month.to_numpy()
    month_factor = np.array([0.92, 0.90, 0.96, 1.00, 1.03, 1.06, 1.08, 1.02, 0.98, 1.04, 1.16, 1.30])[month - 1]
    weights = dow_factor * month_factor
    # Holiday peaks.
    for start, end, lift in [
        ("11-20", "11-30", 1.35),  # Thanksgiving / Black Friday
        ("12-10", "12-24", 1.45),  # Christmas
        ("01-01", "01-05", 0.80),  # post-holiday reset
    ]:
        mask = ((dates.month == int(start[:2])) & (dates.day >= int(start[3:]))) | (
            (dates.month == int(end[:2])) & (dates.day <= int(end[3:]))
        )
        weights = np.where(mask, weights * lift, weights)
    return weights / weights.sum()


def _promo_calendar(
    products: pd.DataFrame,
    stores: pd.DataFrame,
    week_starts: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Weekly store-product promotion plan.

    Promotions are planned at the chain level, with store-level execution. The
    plan is generated first so transaction prices and the demand model see the
    same promotion signal.
    """
    rows: list[tuple] = []
    # Product-level propensity: impulse categories promote more often.
    propensity = {
        "Snacks": 0.18,
        "Beverages": 0.16,
        "Breakfast": 0.12,
        "Coffee & Tea": 0.10,
        "Pantry": 0.11,
        "Personal Care": 0.10,
        "Household": 0.09,
    }
    for product in products.itertuples(index=False):
        base_prob = propensity[product.category]
        for week in week_starts:
            holiday = week.month in (11, 12)
            week_prob = base_prob * (1.35 if holiday else 1.0)
            for store in stores.itertuples(index=False):
                is_promo = rng.random() < week_prob
                discount = 0.0
                if is_promo:
                    discount = float(np.round(rng.choice([0.10, 0.15, 0.20, 0.25, 0.30]), 2))
                rows.append(
                    (
                        store.store_id,
                        product.product_id,
                        week,
                        bool(is_promo),
                        discount,
                    )
                )
    return pd.DataFrame(
        rows, columns=["store_id", "product_id", "week_start", "promotion", "discount_pct"]
    )


def _sample_basket(
    rng: np.random.Generator,
    theme_names: list[str],
    month: int,
    holiday: bool,
) -> list[str]:
    """Choose themes and products for one basket."""
    n_themes = int(rng.choice([1, 2, 3], p=[0.58, 0.27, 0.15]))
    seasonal_weights = np.array(
        [THEME_BASE_WEIGHTS[t] * THEME_SEASONALITY[t][month - 1] for t in theme_names],
        dtype=float,
    )
    seasonal_weights /= seasonal_weights.sum()
    chosen = rng.choice(theme_names, size=n_themes, replace=False, p=seasonal_weights)

    basket: dict[str, int] = {}
    for theme in chosen:
        items = THEMES[theme]
        added = 0
        for product_id, prob in items:
            p = prob
            if holiday:
                p *= CATEGORY_HOLIDAY_LIFT.get(PRODUCT_CATEGORY[product_id], 1.0)
            if rng.random() < p:
                basket[product_id] = basket.get(product_id, 0) + 1
                added += 1
        if added == 0:  # guarantee the theme contributes at least one product
            product_id = items[0][0]
            basket[product_id] = basket.get(product_id, 0) + 1

    # Occasional impulse item outside the theme.
    if rng.random() < 0.18:
        product_id = str(rng.choice(PRODUCT_IDS))
        basket[product_id] = basket.get(product_id, 0) + 1
    return list(basket.keys())


PRODUCT_IDS = [p[0] for p in PRODUCT_SPECS]
PRODUCT_CATEGORY = {p[0]: p[2] for p in PRODUCT_SPECS}


def generate_transactions(n_transactions: int = 90_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    products, stores = _build_master_data()

    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    date_weights = _date_weights(dates)
    chosen_dates = rng.choice(dates, size=n_transactions, p=date_weights)
    chosen_dates = pd.to_datetime(chosen_dates)

    all_weeks = pd.date_range(START_DATE, END_DATE, freq="7D")
    promo = _promo_calendar(products, stores, all_weeks, rng)
    promo_lookup = {
        (row.store_id, row.product_id, row.week_start): (row.promotion, row.discount_pct)
        for row in promo.itertuples(index=False)
    }

    store_ids = stores["store_id"].to_numpy()
    store_weights = stores["size_factor"].to_numpy()
    store_weights = store_weights / store_weights.sum()
    store_lookup = stores.set_index("store_id").to_dict("index")
    product_lookup = products.set_index("product_id").to_dict("index")
    theme_names = list(THEMES.keys())

    rows: list[tuple] = []
    transaction_id = 0
    for date, store_id in zip(chosen_dates, rng.choice(store_ids, size=n_transactions, p=store_weights)):
        transaction_id += 1
        store = store_lookup[store_id]
        week_start = pd.Timestamp(date) - pd.Timedelta(days=pd.Timestamp(date).weekday())
        holiday = pd.Timestamp(date).month in (11, 12)
        basket = _sample_basket(rng, theme_names, pd.Timestamp(date).month, holiday)
        customer_id = f"C{int(rng.integers(1, 20_001)):05d}"
        channel = "Online" if rng.random() < 0.12 else "In-store"

        for product_id in basket:
            product = product_lookup[product_id]
            is_promo, discount = promo_lookup.get((store_id, product_id, week_start), (False, 0.0))
            base_price = product["unit_price"] * store["price_factor"]
            price_noise = 1.0 + rng.normal(0, 0.015)
            unit_price = max(0.49, round(base_price * (1 - discount) * price_noise, 2))

            qty = int(rng.choice([1, 2, 3], p=[0.66, 0.24, 0.10]))
            if is_promo and rng.random() < 0.35:
                qty += 1
            if product["category"] in ("Household", "Personal Care") and rng.random() < 0.15:
                qty += 1

            rows.append(
                (
                    f"T{transaction_id:07d}",
                    pd.Timestamp(date).date().isoformat(),
                    store_id,
                    customer_id,
                    product_id,
                    qty,
                    unit_price,
                    float(discount),
                    bool(is_promo),
                    channel,
                )
            )

    transactions = pd.DataFrame(
        rows,
        columns=[
            "transaction_id",
            "date",
            "store_id",
            "customer_id",
            "product_id",
            "quantity",
            "unit_price",
            "discount_pct",
            "promotion",
            "channel",
        ],
    )
    transactions["date"] = pd.to_datetime(transactions["date"])
    transactions["sales_amount"] = (transactions["quantity"] * transactions["unit_price"]).round(2)
    return transactions


def generate_inventory_snapshot(
    transactions: pd.DataFrame, products: pd.DataFrame, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    daily = (
        transactions.groupby(["store_id", "product_id"], as_index=False)
        .agg(total_units=("quantity", "sum"))
        .assign(mean_daily=lambda d: d["total_units"] / 728.0)
    )
    # Every store carries every product in this synthetic chain.
    stores = pd.DataFrame({"store_id": sorted(transactions["store_id"].unique())})
    grid = stores.merge(products[["product_id", "moq", "pack_size"]], how="cross")
    snapshot = grid.merge(daily, on=["store_id", "product_id"], how="left").fillna({"total_units": 0, "mean_daily": 0})

    def round_to_pack(value: float, pack: int) -> int:
        return int(max(pack, np.ceil(value / pack) * pack))

    rows = []
    for row in snapshot.itertuples(index=False):
        mean_daily = float(row.mean_daily)
        on_hand = int(round(mean_daily * rng.uniform(3, 30)))
        in_transit = int(round(mean_daily * rng.uniform(1, 7))) if rng.random() < 0.35 else 0
        rows.append(
            (
                row.store_id,
                row.product_id,
                on_hand,
                in_transit,
                round(mean_daily * 10, 1),
                round(mean_daily * 28, 1),
                round_to_pack(mean_daily * 14, int(row.pack_size)),
                (pd.Timestamp(END_DATE) - pd.Timedelta(days=int(rng.integers(0, 15)))).date().isoformat(),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "store_id",
            "product_id",
            "on_hand_units",
            "in_transit_units",
            "current_rop",
            "current_order_up_to",
            "current_order_qty",
            "last_order_date",
        ],
    )


def generate_all(n_transactions: int = 90_000, seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    products, stores = _build_master_data()
    products.to_csv(RAW_DIR / "products.csv", index=False)
    stores.to_csv(RAW_DIR / "stores.csv", index=False)

    transactions = generate_transactions(n_transactions, seed)
    transactions.to_csv(RAW_DIR / "transactions.csv", index=False)

    snapshot = generate_inventory_snapshot(transactions, products, seed)
    snapshot.to_csv(RAW_DIR / "inventory_snapshot.csv", index=False)

    print(f"Products: {len(products):,}")
    print(f"Stores: {len(stores):,}")
    print(f"Transactions: {transactions['transaction_id'].nunique():,}")
    print(f"Line items: {len(transactions):,}")
    print(f"Revenue: ${transactions['sales_amount'].sum():,.2f}")
    print(f"Date range: {transactions['date'].min().date()} to {transactions['date'].max().date()}")
    print(f"Saved raw data to {RAW_DIR}")
    return products, stores, transactions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic retail data.")
    parser.add_argument("--transactions", type=int, default=90_000, help="Number of baskets to generate.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    generate_all(args.transactions, args.seed)


if __name__ == "__main__":
    main()
