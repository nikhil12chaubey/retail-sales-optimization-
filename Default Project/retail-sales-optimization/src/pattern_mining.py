"""Market-basket analysis and cross-category affinity mining."""

from __future__ import annotations

import calendar
import json
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

try:
    from .config import OUTPUT_DIR, PROCESSED_DIR
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import OUTPUT_DIR, PROCESSED_DIR  # noqa: E402


def _basket_matrix(transactions: pd.DataFrame) -> pd.DataFrame:
    """Transaction x product boolean matrix for the most recent 52 weeks."""
    max_date = transactions["date"].max()
    recent = transactions[transactions["date"] > max_date - pd.Timedelta(days=364)]
    basket = (
        recent.groupby(["transaction_id", "product_name"], observed=True)
        .size()
        .unstack(fill_value=0)
        .gt(0)
    )
    # A basket with one item cannot contribute a cross-sell rule.
    basket = basket[basket.sum(axis=1) >= 2]
    return basket


def mine_rules(
    transactions: pd.DataFrame,
    min_support: float = 0.01,
    min_confidence: float = 0.25,
    min_lift: float = 1.20,
    max_len: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    basket = _basket_matrix(transactions)
    itemsets = fpgrowth(basket, min_support=min_support, use_colnames=True, max_len=max_len)
    itemsets["length"] = itemsets["itemsets"].apply(len)
    itemsets["itemset"] = itemsets["itemsets"].apply(lambda x: " + ".join(sorted(x)))
    itemsets = itemsets.sort_values(["support", "length"], ascending=[False, False]).reset_index(drop=True)

    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules[(rules["lift"] >= min_lift) & (rules["support"] >= min_support)].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda x: " + ".join(sorted(x)))
    rules["consequents"] = rules["consequents"].apply(lambda x: " + ".join(sorted(x)))
    rules["rule"] = rules["antecedents"] + " → " + rules["consequents"]
    rules["rule_strength"] = rules["lift"] * rules["confidence"]
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    rules["rank"] = np.arange(1, len(rules) + 1)

    pattern_kpis = {
        "baskets_analyzed": int(len(basket)),
        "products": int(basket.shape[1]),
        "frequent_itemsets": int(len(itemsets)),
        "rules": int(len(rules)),
        "min_support": min_support,
        "min_confidence": min_confidence,
        "min_lift": min_lift,
        "top_rule": str(rules.iloc[0]["rule"]) if len(rules) else "",
        "top_lift": float(rules.iloc[0]["lift"]) if len(rules) else 0.0,
        "top_rule_confidence": float(rules.iloc[0]["confidence"]) if len(rules) else 0.0,
        "top_rule_support": float(rules.iloc[0]["support"]) if len(rules) else 0.0,
    }
    return rules, itemsets, pattern_kpis


def category_affinity(transactions: pd.DataFrame) -> pd.DataFrame:
    tx_cat = transactions[["transaction_id", "category"]].drop_duplicates()
    matrix = pd.crosstab(tx_cat["transaction_id"], tx_cat["category"]).gt(0).astype(int)
    p = matrix.mean()
    co = matrix.T.dot(matrix) / len(matrix)
    lift = pd.DataFrame(
        np.asarray(co) / np.outer(p.to_numpy(), p.to_numpy()),
        index=co.index,
        columns=co.columns,
    )
    rows = []
    for a in lift.index:
        for b in lift.columns:
            rows.append(
                {
                    "category_a": a,
                    "category_b": b,
                    "co_occurrence": float(co.loc[a, b]),
                    "lift": float(lift.loc[a, b]),
                    "support_a": float(p.loc[a]),
                    "support_b": float(p.loc[b]),
                }
            )
    return pd.DataFrame(rows)


def category_month_seasonality(transactions: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        transactions.groupby(["month", "category"], as_index=False)
        .agg(revenue=("sales_amount", "sum"), units=("quantity", "sum"))
    )
    monthly["month_name"] = monthly["month"].map(lambda m: calendar.month_abbr[int(m)])
    total = monthly.groupby("month")["revenue"].transform("sum")
    monthly["share"] = monthly["revenue"] / total
    return monthly.sort_values(["month", "category"])


def run_pattern_mining(transactions: pd.DataFrame | None = None) -> dict[str, pd.DataFrame | dict]:
    if transactions is None:
        transactions = pd.read_parquet(PROCESSED_DIR / "transactions_enriched.parquet")

    rules, itemsets, kpis = mine_rules(transactions)
    affinity = category_affinity(transactions)
    seasonality = category_month_seasonality(transactions)

    rules.to_csv(OUTPUT_DIR / "association_rules.csv", index=False)
    itemsets.to_csv(OUTPUT_DIR / "frequent_itemsets.csv", index=False)
    affinity.to_csv(OUTPUT_DIR / "category_affinity.csv", index=False)
    seasonality.to_csv(OUTPUT_DIR / "category_month_seasonality.csv", index=False)
    (OUTPUT_DIR / "pattern_kpis.json").write_text(json.dumps(kpis, indent=2), encoding="utf-8")

    print(f"Baskets analysed: {kpis['baskets_analyzed']:,}")
    print(f"Frequent itemsets: {kpis['frequent_itemsets']:,}")
    print(f"Association rules: {kpis['rules']:,}")
    if kpis["rules"]:
        print(
            f"Top rule: {str(kpis['top_rule']).replace('→', '->')} "
            f"(lift={kpis['top_lift']:.2f}, confidence={kpis['top_rule_confidence']:.1%})"
        )
    return {
        "rules": rules,
        "itemsets": itemsets,
        "affinity": affinity,
        "seasonality": seasonality,
        "kpis": kpis,
    }


if __name__ == "__main__":
    run_pattern_mining()
