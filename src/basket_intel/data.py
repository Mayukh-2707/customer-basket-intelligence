"""Loading raw transactions and turning them into a one-hot basket matrix."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_transactions(path: str | Path) -> list[list[str]]:
    """Read a basket-per-line CSV (items separated by commas) into a list of baskets.

    Duplicate items inside a basket are dropped and whitespace is stripped.
    """
    baskets: list[list[str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            items = sorted({x.strip() for x in line.strip().split(",") if x.strip()})
            if items:
                baskets.append(items)
    return baskets


def basket_matrix(baskets: list[list[str]]) -> pd.DataFrame:
    """One-hot encode baskets into a boolean (n_baskets x n_items) DataFrame."""
    items = sorted({i for b in baskets for i in b})
    index = {item: j for j, item in enumerate(items)}
    mat = np.zeros((len(baskets), len(items)), dtype=bool)
    for r, b in enumerate(baskets):
        mat[r, [index[i] for i in b]] = True
    return pd.DataFrame(mat, columns=items)


def profile(baskets: list[list[str]], onehot: pd.DataFrame) -> dict:
    """Headline descriptive statistics of the transaction log."""
    sizes = np.array([len(b) for b in baskets])
    item_freq = onehot.mean().sort_values(ascending=False)
    density = onehot.values.mean()
    return {
        "n_baskets": int(len(baskets)),
        "n_items": int(onehot.shape[1]),
        "mean_basket_size": float(sizes.mean()),
        "median_basket_size": float(np.median(sizes)),
        "max_basket_size": int(sizes.max()),
        "single_item_share": float((sizes == 1).mean()),
        "matrix_density": float(density),
        "top_items": item_freq.head(10).round(4).to_dict(),
        "items_for_80pct_of_purchases": int(
            (onehot.sum().sort_values(ascending=False).cumsum() / onehot.values.sum() < 0.8).sum() + 1
        ),
    }
