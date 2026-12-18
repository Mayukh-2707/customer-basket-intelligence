"""Turning association rules into next-item recommendations, and testing them offline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


@dataclass
class RuleRecommender:
    """Recommend items a shopper is likely to add, given what is already in the cart.

    For each candidate item c, every rule A -> {c} whose antecedent A is contained in
    the cart is a piece of evidence. The candidate's score is the best value of

        confidence * lift ** gamma  =  P(c | A) * (P(c | A) / P(c)) ** gamma

    among those rules. gamma = 0 ranks by pure confidence, which mostly re-suggests
    best-sellers; gamma > 0 rewards items that are *specifically* linked to the cart.
    Items that no rule reaches fall back to overall popularity, so the recommender
    always returns k items.
    """

    rules: pd.DataFrame
    popularity: pd.Series  # item -> support
    gamma: float = 0.5

    def __post_init__(self) -> None:
        single = self.rules[self.rules["consequents"].apply(len) == 1].copy()
        single["item"] = single["consequents"].apply(lambda s: next(iter(s)))
        self._rules = single[["antecedents", "item", "confidence", "lift"]].to_records(index=False)

    def recommend(self, cart: set[str], k: int = 5, explain: bool = False):
        best: dict[str, tuple[float, float, frozenset]] = {}
        for ant, item, conf, lift in self._rules:
            if item in cart or not ant <= cart:
                continue
            score = conf * lift ** self.gamma
            if item not in best or score > best[item][0]:
                best[item] = (score, lift, ant)
        ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)
        out = [(item, score, lift, ant) for item, (score, lift, ant) in ranked[:k]]
        if len(out) < k:  # popularity fallback
            taken = cart | {o[0] for o in out}
            for item, sup in self.popularity.items():
                if len(out) == k:
                    break
                if item not in taken:
                    out.append((item, float(sup), 1.0, frozenset()))
        if explain:
            return pd.DataFrame(out, columns=["item", "score", "lift", "because_cart_has"])
        return [o[0] for o in out]


def holdout_evaluation(recommend_fn, test_baskets, k_values=(1, 3, 5, 10), seed: int = 0,
                       head_items: set[str] | None = None) -> dict:
    """Leave-one-out test: hide one random item from each test basket (size >= 2),
    recommend from the rest, and check whether the hidden item is in the top k.

    Returns hit rate @k (share of baskets where the hidden item was recovered), mean
    reciprocal rank, the same hit rates restricted to "long-tail" hidden items (not in
    `head_items`, e.g. the 10 best-sellers), and catalogue coverage: how many distinct
    products ever appear in a top-5 list.
    """
    rng = np.random.default_rng(seed)
    kmax = max(k_values)
    head_items = head_items or set()
    hits = {k: 0 for k in k_values}
    tail_hits = {k: 0 for k in k_values}
    rr, n, n_tail = 0.0, 0, 0
    shown: set[str] = set()
    for b in test_baskets:
        if len(b) < 2:
            continue
        hidden = b[rng.integers(len(b))]
        cart = set(b) - {hidden}
        recs = recommend_fn(cart, kmax)
        shown.update(recs[:5])
        n += 1
        tail = hidden not in head_items
        n_tail += tail
        if hidden in recs:
            rank = recs.index(hidden) + 1
            rr += 1 / rank
            for k in k_values:
                hits[k] += rank <= k
                tail_hits[k] += tail and rank <= k
    return {
        "n_test_baskets": n,
        **{f"hit_rate@{k}": hits[k] / n for k in k_values},
        "mrr@10": rr / n,
        "n_long_tail_targets": n_tail,
        **{f"long_tail_hit_rate@{k}": tail_hits[k] / max(n_tail, 1) for k in k_values},
        "catalogue_coverage@5": len(shown),
    }


def add_significance(rules: pd.DataFrame, n_baskets: int, alpha: float = 0.05) -> pd.DataFrame:
    """Attach a one-sided Fisher exact test p-value (is co-purchase above chance?)
    to each rule, with Benjamini-Hochberg control of the false discovery rate."""
    rules = rules.copy()
    pvals = []
    for s_a, s_c, s_ac in rules[["antecedent_support", "consequent_support", "support"]].itertuples(index=False):
        a_c = round(s_ac * n_baskets)
        a = round(s_a * n_baskets)
        c = round(s_c * n_baskets)
        table = [[a_c, a - a_c], [c - a_c, n_baskets - a - c + a_c]]
        pvals.append(fisher_exact(table, alternative="greater")[1])
    p = np.array(pvals)
    order = np.argsort(p)
    m = len(p)
    q = np.empty(m)
    q[order] = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    rules["p_value"] = p
    rules["q_value_bh"] = np.minimum(q, 1.0)
    rules["significant"] = rules["q_value_bh"] < alpha
    return rules
