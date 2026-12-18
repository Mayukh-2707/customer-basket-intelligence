"""End-to-end pipeline: profile -> mine -> test significance -> recommend -> evaluate -> visualise.

    python run_pipeline.py                      # default thresholds
    python run_pipeline.py --min-support 0.005  # explore more rules
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from basket_intel.apriori import apriori, association_rules, fmt
from basket_intel.data import basket_matrix, load_transactions, profile
from basket_intel.recommend import RuleRecommender, add_significance, holdout_evaluation
from basket_intel import viz

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "groceries.csv")
    ap.add_argument("--min-support", type=float, default=0.01)
    ap.add_argument("--min-confidence", type=float, default=0.30)
    ap.add_argument("--min-lift", type=float, default=1.0)
    ap.add_argument("--rec-min-support", type=float, default=0.002,
                    help="lower support used to mine the recommender's rule base")
    ap.add_argument("--gamma", type=float, default=0.5, help="lift weight in the recommender score")
    ap.add_argument("--out", default=ROOT / "outputs")
    args = ap.parse_args()
    out = Path(args.out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)

    # 1. Data and profile
    baskets = load_transactions(args.data)
    X = basket_matrix(baskets)
    prof = profile(baskets, X)
    print(f"{prof['n_baskets']:,} baskets, {prof['n_items']} products, mean size {prof['mean_basket_size']:.2f}")

    # 2. Frequent itemsets and rules on the full log (the descriptive analysis)
    itemsets = apriori(X, args.min_support)
    rules = association_rules(itemsets, args.min_confidence, args.min_lift)
    rules = add_significance(rules, len(baskets))
    print(f"{len(itemsets)} frequent itemsets, {len(rules)} rules "
          f"({rules['significant'].sum()} significant at FDR 5%)")

    export = rules.copy()
    export["antecedents"] = export["antecedents"].apply(fmt)
    export["consequents"] = export["consequents"].apply(fmt)
    export.round(5).to_csv(out / "association_rules.csv", index=False)
    iexp = itemsets.copy()
    iexp["itemsets"] = iexp["itemsets"].apply(fmt)
    iexp.round(5).to_csv(out / "frequent_itemsets.csv", index=False)

    # 3. Recommender: mine rules on 80% of baskets, test on the unseen 20%
    rng = random.Random(42)
    idx = list(range(len(baskets)))
    rng.shuffle(idx)
    cut = int(0.8 * len(idx))
    train = [baskets[i] for i in idx[:cut]]
    test = [baskets[i] for i in idx[cut:]]
    Xtr = basket_matrix(train)
    rec_rules = association_rules(apriori(Xtr, args.rec_min_support), min_confidence=0.0, min_lift=1.0)
    popularity = Xtr.mean().sort_values(ascending=False)
    model = RuleRecommender(rec_rules, popularity, gamma=args.gamma)
    confidence_only = RuleRecommender(rec_rules, popularity, gamma=0.0)
    head = set(popularity.index[:10])

    def popular(cart, k):
        return [i for i in popularity.index if i not in cart][:k]

    results = {
        "Popularity baseline": holdout_evaluation(popular, test, head_items=head),
        "Rules, confidence only": holdout_evaluation(confidence_only.recommend, test, head_items=head),
        f"Rules, confidence x lift^{args.gamma:g}": holdout_evaluation(model.recommend, test, head_items=head),
    }
    for name, r in results.items():
        print(f"{name:22s} hit@1 {r['hit_rate@1']:.3f}  hit@5 {r['hit_rate@5']:.3f}  "
              f"hit@10 {r['hit_rate@10']:.3f}  tail hit@10 {r['long_tail_hit_rate@10']:.3f}  "
              f"coverage {r['catalogue_coverage@5']}")

    examples = {}
    for cart in [{"butter", "whipped/sour cream"}, {"citrus fruit", "root vegetables"},
                 {"beef", "onions"}, {"soda", "bottled beer"}]:
        recs = model.recommend(cart, k=3, explain=True)
        examples[" + ".join(sorted(cart))] = [
            {"item": r.item, "score": round(float(r.score), 3), "lift": round(float(r.lift), 2),
             "because": fmt(r.because_cart_has)} for r in recs.itertuples()
        ]

    # 4. Figures
    viz.top_items(X, fig / "01_top_items.png")
    viz.basket_sizes(baskets, fig / "02_basket_sizes.png")
    viz.rules_scatter(rules, fig / "03_rules_scatter.png")
    viz.lift_heatmap(X, fig / "04_lift_heatmap.png")
    hubs = viz.affinity_network(rules, X, fig / "05_affinity_network.png")
    viz.interactive_network(rules, X, out / "affinity_network.html")
    viz.evaluation_chart(results, fig / "06_recommender_evaluation.png")

    summary = {
        "profile": prof,
        "thresholds": {k: v for k, v in vars(args).items() if k.startswith(("min", "rec", "gamma"))},
        "n_frequent_itemsets": int(len(itemsets)),
        "itemsets_by_length": {int(k): int(v) for k, v in itemsets["length"].value_counts().sort_index().items()},
        "n_rules": int(len(rules)),
        "n_significant_rules_fdr5": int(rules["significant"].sum()),
        "rule_lift_median": float(rules["lift"].median()),
        "rule_lift_max": float(rules["lift"].max()),
        "rule_confidence_median": float(rules["confidence"].median()),
        "hub_products": sorted(hubs),
        "top_rules": export.head(10)[["antecedents", "consequents", "support", "confidence", "lift"]]
        .round(3).to_dict(orient="records"),
        "recommender": {"train_baskets": len(train), "test_baskets": len(test),
                        "rule_base_size": int(len(rec_rules)), "results": results, "examples": examples},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"Outputs written to {out}/")


if __name__ == "__main__":
    main()
