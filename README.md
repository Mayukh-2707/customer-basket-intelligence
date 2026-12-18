# 🛒 Customer Basket Intelligence

**What will this customer buy next?** This project uses market-basket analysis on 9,835 real grocery transactions. It mines frequent purchase patterns with a **from-scratch Apriori**, tests each association rule for **statistical significance**, and turns the rules into a **next-item recommender**. The recommender is tested offline on baskets it has never seen.

![Product affinity network](outputs/figures/05_affinity_network.png)

## Highlights

| | |
|---|---|
| Transactions analysed | **9,835 baskets · 169 products** (mean 4.4 items per basket) |
| Frequent itemsets (support ≥ 1%) | **333** (88 single items, 213 pairs, 32 triples) |
| Association rules (confidence ≥ 30%, lift > 1) | **125**, all significant at a 5% false-discovery rate |
| Strongest rule | citrus fruit + other vegetables → root vegetables, **lift 3.3×** |
| Highest-confidence rule | citrus fruit + root vegetables → other vegetables, **59%** |
| Recommender vs. popularity, long-tail hit rate @10 | **16.5% vs 4.9% (3.4×)** |
| Recommender vs. popularity, catalogue coverage | **47 vs 15 products** |

## What's inside

```
├── src/basket_intel/
│   ├── data.py        # load transactions → one-hot basket matrix, descriptive profile
│   ├── apriori.py     # Apriori written from scratch (vectorised) + rule metrics
│   ├── recommend.py   # rule-based recommender, Fisher-exact significance + BH-FDR, offline evaluation
│   └── viz.py         # static figures (matplotlib) + interactive network (plotly)
├── run_pipeline.py    # one command: profile → mine → test → recommend → evaluate → plot
├── notebooks/basket_analysis.ipynb   # executed walkthrough with commentary
├── tests/             # checks the custom Apriori against mlxtend, exactly
├── data/groceries.csv
└── outputs/           # rules, itemsets, summary.json, figures, interactive HTML network
```

## Method

**1. Basket matrix.** Raw transaction logs are turned into a boolean baskets × products matrix (2.6% dense). Profiling shows strong concentration: 54 of 169 products account for 80% of all purchases, and 22% of baskets contain one item.

**2. Apriori from scratch.** `apriori.py` runs the level-wise search. It joins frequent *k*-itemsets that share a prefix, prunes any candidate with an infrequent subset (the Apriori property), and counts support with a bitwise AND across basket columns. The test suite checks that it returns **exactly** the same itemsets, supports, confidences and lifts as `mlxtend`.

For a rule A → C:

| metric | definition | reading |
|---|---|---|
| support | P(A ∪ C) | how common the combination is |
| confidence | P(C \| A) | how often C follows A |
| lift | P(A, C) / P(A)P(C) | co-occurrence relative to chance (1 = independent) |
| leverage, conviction | also reported | |

**3. Are the rules real?** Mining thousands of combinations will surface some patterns by chance. Each rule gets a one-sided **Fisher exact test** on its 2×2 contingency table. **Benjamini–Hochberg** correction then controls the false-discovery rate across all rules.

**4. Recommender.** For a cart, each candidate item *c* is scored by the best `confidence × lift^γ` over rules A → {c} with A ⊆ cart. Each recommendation can be explained ("because your cart has beef"). With γ = 0 the ranking is pure confidence, which mostly re-suggests best-sellers. γ = 0.5 rewards items that are *specifically* linked to the cart. Items no rule reaches fall back to popularity.

**5. Offline evaluation.** Rules are mined on 80% of baskets only. For each held-out basket, one random item is hidden and the model must recover it from the rest.

![Evaluation](outputs/figures/06_recommender_evaluation.png)

| model | hit@1 | hit@5 | hit@10 | long-tail hit@10 | coverage@5 |
|---|---|---|---|---|---|
| Popularity baseline | 9.0% | 27.6% | 39.5% | 4.9% | 15 |
| Rules, confidence only | 8.9% | 27.1% | 40.8% | 13.2% | 32 |
| **Rules, confidence × lift^0.5** | 8.4% | 26.4% | **41.2%** | **16.5%** | **47** |

**An honest reading:** demand in this store is dominated by a few staples, so "recommend whole milk" is a hard baseline to beat on raw hit rate. The rule-based model matches it overall. Its real value is **discovery**: it finds the items a shopper actually wanted outside the top sellers 3.4× as often, and it draws on 3× more of the catalogue. Those are the recommendations that change what people buy.

## Business insights

![Lift heatmap](outputs/figures/04_lift_heatmap.png)

* **Hub products:** *whole milk*, *other vegetables*, *root vegetables*, *yogurt* and *beef* are the most-connected nodes. They anchor large "full grocery run" baskets, so placing complementary items near them should lift basket size.
* **Meal-driven bundles:** beef → root vegetables (3.0×), and fruit + vegetable triples that all point to more produce (lift > 3×). These suit recipe bundles and shelf adjacency.
* **Dairy cluster:** curd + whole milk → yogurt (2.8×) and whipped/sour cream with butter. A natural cross-promotion group.
* **Separate shopping missions:** canned beer co-occurs with most staples **below** chance (lift 0.3–0.6×). It is a quick-trip purchase, so grocery cross-sells aimed at it would be wasted.

<p float="left">
  <img src="outputs/figures/03_rules_scatter.png" width="49%" />
  <img src="outputs/figures/01_top_items.png" width="49%" />
</p>

An interactive, hoverable version of the network is in [`outputs/affinity_network.html`](outputs/affinity_network.html). Download it and open it in a browser.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python run_pipeline.py                       # full pipeline (~1.5 min)
PYTHONPATH=src python run_pipeline.py --min-support 0.005   # explore more rules
PYTHONPATH=src pytest -q                                    # tests
```

```python
from basket_intel.recommend import RuleRecommender
model.recommend({"beef", "onions"}, k=3, explain=True)
#   item               score  lift  because_cart_has
#   other vegetables   0.72   2.40  onions
#   root vegetables    0.58   3.08  beef
#   whole milk         0.51   1.60  beef
```

## Data

The *Groceries* dataset: one month of point-of-sale transactions from a real grocery outlet, aggregated to 169 product categories. Source: Hahsler, Hornik & Reutterer (2006), *Implications of probabilistic data modeling for mining association rules*, distributed with the R package [`arules`](https://cran.r-project.org/package=arules).

---
**Mayukh Mandal** · B.S. Mathematics & Computing, M.S. Statistics & Data Science · IIT Kharagpur
