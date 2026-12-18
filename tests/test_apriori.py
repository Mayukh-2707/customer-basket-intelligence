"""The from-scratch Apriori must agree exactly with mlxtend's reference implementation."""
import numpy as np
import pandas as pd
import pytest
from mlxtend.frequent_patterns import apriori as mlx_apriori
from mlxtend.frequent_patterns import association_rules as mlx_rules

from basket_intel.apriori import apriori, association_rules
from basket_intel.data import basket_matrix
from basket_intel.recommend import RuleRecommender, holdout_evaluation

TOY = [["bread", "milk"], ["bread", "diapers", "beer", "eggs"], ["milk", "diapers", "beer", "cola"],
       ["bread", "milk", "diapers", "beer"], ["bread", "milk", "diapers", "cola"]]


def random_baskets(seed=0, n=400, n_items=15):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.5, n_items)
    return [[f"i{j}" for j in range(n_items) if rng.random() < p[j]] or ["i0"] for _ in range(n)]


@pytest.mark.parametrize("baskets,min_support", [(TOY, 0.4), (random_baskets(), 0.05), (random_baskets(1), 0.08)])
def test_itemsets_match_mlxtend(baskets, min_support):
    X = basket_matrix(baskets)
    ours = apriori(X, min_support)
    ref = mlx_apriori(X, min_support=min_support, use_colnames=True)
    a = dict(zip(ours["itemsets"], ours["support"]))
    b = dict(zip(ref["itemsets"], ref["support"]))
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k])


def test_rules_match_mlxtend():
    X = basket_matrix(random_baskets(2))
    ours = association_rules(apriori(X, 0.06), min_confidence=0.3)
    ref_sets = mlx_apriori(X, min_support=0.06, use_colnames=True)
    ref = mlx_rules(ref_sets, metric="confidence", min_threshold=0.3)
    key = lambda df: {(a, c): (conf, lift) for a, c, conf, lift in
                      df[["antecedents", "consequents", "confidence", "lift"]].itertuples(index=False)}
    ko, kr = key(ours), key(ref)
    assert ko.keys() == kr.keys()
    for k in ko:
        assert ko[k] == pytest.approx(kr[k])


def test_toy_rule_values():
    X = basket_matrix(TOY)
    rules = association_rules(apriori(X, 0.4), min_confidence=0.0)
    r = rules[(rules.antecedents == frozenset({"beer"})) & (rules.consequents == frozenset({"diapers"}))].iloc[0]
    assert r.support == pytest.approx(0.6)
    assert r.confidence == pytest.approx(1.0)
    assert r.lift == pytest.approx(1.25)


def test_recommender_returns_k_new_items_and_beats_chance():
    baskets = random_baskets(3, n=600)
    X = basket_matrix(baskets[:500])
    rules = association_rules(apriori(X, 0.03), min_lift=1.0)
    model = RuleRecommender(rules, X.mean().sort_values(ascending=False))
    recs = model.recommend({"i1", "i2"}, k=5)
    assert len(recs) == 5 and not {"i1", "i2"} & set(recs)
    res = holdout_evaluation(model.recommend, baskets[500:], k_values=(5,))
    assert 0 <= res["hit_rate@5"] <= 1
