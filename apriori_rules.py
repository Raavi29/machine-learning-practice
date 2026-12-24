"""
Apriori association-rule mining  (ML assignment 8)
==================================================

Finds "if this, then that" rules in the pollution data, e.g. "high industrial
waste AND low renewable energy -> high CO2". Each record is turned into a set of
items by splitting numeric columns at their median into Low/High. Then the
Apriori algorithm finds frequent itemsets and rules with support, confidence and
lift.

This is a small, self-contained implementation (no mlxtend needed) so you can
see exactly how support/confidence/lift are computed.

Run:  python machine-learning/apriori_rules.py
"""

from __future__ import annotations

import os
import sys
from itertools import combinations

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _data import global_pollution  # noqa: E402


def make_transactions(seed: int = 42) -> list[frozenset]:
    df = global_pollution(seed=seed)
    cols = ["Air_Pollution_Index", "Industrial_Waste_tons", "Renewable_Energy_pct",
            "CO2_Emissions_MT", "Energy_Recovered_GWh"]
    short = {"Air_Pollution_Index": "Air", "Industrial_Waste_tons": "Waste",
             "Renewable_Energy_pct": "Renew", "CO2_Emissions_MT": "CO2",
             "Energy_Recovered_GWh": "Energy"}
    transactions = []
    medians = {c: df[c].median() for c in cols}
    for _, row in df.iterrows():
        items = {f"{short[c]}={'High' if row[c] > medians[c] else 'Low'}"
                 for c in cols}
        transactions.append(frozenset(items))
    return transactions


def support(itemset: frozenset, transactions: list[frozenset]) -> float:
    hits = sum(1 for t in transactions if itemset <= t)
    return hits / len(transactions)


def apriori(transactions: list[frozenset], min_support: float = 0.3):
    """Return {itemset: support} for all itemsets above min_support."""
    items = {frozenset([i]) for t in transactions for i in t}
    frequent: dict[frozenset, float] = {}
    current = {i for i in items if support(i, transactions) >= min_support}
    k = 1
    while current:
        for itemset in current:
            frequent[itemset] = support(itemset, transactions)
        # build (k+1)-itemsets by unioning pairs of the current frequent ones
        candidates = set()
        current_list = list(current)
        for i in range(len(current_list)):
            for j in range(i + 1, len(current_list)):
                union = current_list[i] | current_list[j]
                if len(union) == k + 1:
                    candidates.add(union)
        current = {c for c in candidates if support(c, transactions) >= min_support}
        k += 1
    return frequent


def rules(frequent: dict[frozenset, float], transactions: list[frozenset],
          min_confidence: float = 0.6):
    out = []
    for itemset, sup in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for antecedent in combinations(itemset, r):
                antecedent = frozenset(antecedent)
                consequent = itemset - antecedent
                conf = sup / support(antecedent, transactions)
                if conf >= min_confidence:
                    lift = conf / support(consequent, transactions)
                    out.append((antecedent, consequent, sup, conf, lift))
    out.sort(key=lambda x: x[4], reverse=True)   # strongest lift first
    return out


def main() -> None:
    tx = make_transactions()
    freq = apriori(tx, min_support=0.3)
    print(f"Found {len(freq)} frequent itemsets (min_support=0.3).")
    print("\nTop association rules (min_confidence=0.6), by lift:")
    for ant, con, sup, conf, lift in rules(freq, tx)[:8]:
        a = ", ".join(sorted(ant))
        c = ", ".join(sorted(con))
        print(f"  {a:35s} => {c:20s} "
              f"sup={sup:.2f} conf={conf:.2f} lift={lift:.2f}")
    print("\nLift > 1 means the two sides occur together more than chance "
          "would predict -- that is a genuine association worth reporting.")


if __name__ == "__main__":
    main()
