"""A from-scratch, vectorised Apriori implementation and association-rule generator.

Written without mlxtend so every step of the algorithm is visible; the test suite
checks that it returns exactly the same itemsets and rules as mlxtend.

Notation for a rule A -> C over N baskets:
    support(X)      = |{baskets containing X}| / N
    confidence      = support(A u C) / support(A)          = P(C | A)
    lift            = confidence / support(C)              = P(A, C) / (P(A) P(C))
    leverage        = support(A u C) - support(A) support(C)
    conviction      = (1 - support(C)) / (1 - confidence)
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def _support(cols: np.ndarray, itemset: tuple[int, ...]) -> float:
    return float(np.logical_and.reduce(cols[list(itemset)], axis=0).mean())


def apriori(onehot: pd.DataFrame, min_support: float, max_len: int | None = None) -> pd.DataFrame:
    """Return all itemsets with support >= min_support.

    Level-wise search: frequent k-itemsets are joined on their first k-1 items to
    make (k+1)-candidates, any candidate with an infrequent k-subset is pruned
    (the Apriori property), and the survivors are counted with a bitwise AND.
    """
    cols = onehot.values.T  # (n_items, n_baskets) boolean
    names = np.array(onehot.columns)
    item_support = cols.mean(axis=1)

    level = {(i,): float(s) for i, s in enumerate(item_support) if s >= min_support}
    frequent = dict(level)
    k = 1
    while level and (max_len is None or k < max_len):
        prev = sorted(level)
        prev_set = set(prev)
        candidates = []
        for a in range(len(prev)):
            for b in range(a + 1, len(prev)):
                x, y = prev[a], prev[b]
                if x[:-1] != y[:-1]:
                    break  # sorted, so no later y shares the prefix
                cand = x + (y[-1],)
                if all(sub in prev_set for sub in combinations(cand, k)):
                    candidates.append(cand)
        level = {}
        for cand in candidates:
            s = _support(cols, cand)
            if s >= min_support:
                level[cand] = s
        frequent.update(level)
        k += 1

    rows = [(frozenset(names[list(idx)]), s, len(idx)) for idx, s in frequent.items()]
    out = pd.DataFrame(rows, columns=["itemsets", "support", "length"])
    return out.sort_values(["length", "support"], ascending=[True, False]).reset_index(drop=True)


def association_rules(itemsets: pd.DataFrame, min_confidence: float = 0.0, min_lift: float = 0.0) -> pd.DataFrame:
    """Generate every rule A -> C (A, C non-empty, disjoint) from the frequent itemsets."""
    support = dict(zip(itemsets["itemsets"], itemsets["support"]))
    rows = []
    for itemset, s_ac in support.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for r in range(1, len(items)):
            for ant in combinations(items, r):
                a = frozenset(ant)
                c = itemset - a
                s_a, s_c = support[a], support[c]
                conf = s_ac / s_a
                lift = conf / s_c
                if conf < min_confidence or lift < min_lift:
                    continue
                conviction = np.inf if conf == 1 else (1 - s_c) / (1 - conf)
                rows.append({
                    "antecedents": a,
                    "consequents": c,
                    "antecedent_support": s_a,
                    "consequent_support": s_c,
                    "support": s_ac,
                    "confidence": conf,
                    "lift": lift,
                    "leverage": s_ac - s_a * s_c,
                    "conviction": conviction,
                })
    rules = pd.DataFrame(rows)
    if rules.empty:
        return rules
    return rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def fmt(itemset: frozenset) -> str:
    return " + ".join(sorted(itemset))
