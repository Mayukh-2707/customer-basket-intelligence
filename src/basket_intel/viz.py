"""Static (PNG) and interactive (HTML) figures for the basket analysis."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .apriori import fmt

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
GREY = "#b3b3b3"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "axes.titlelocation": "left",
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def top_items(onehot: pd.DataFrame, out: Path, n: int = 20):
    freq = onehot.mean().sort_values(ascending=True).tail(n) * 100
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(freq.index, freq.values, color=BLUE, height=0.7)
    for y, v in enumerate(freq.values):
        ax.text(v + 0.3, y, f"{v:.1f}%", va="center", color=TEXT_2, fontsize=8.5)
    ax.set_xlabel("Share of baskets containing the item (%)")
    ax.set_title(f"Top {n} products by basket penetration")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _save(fig, out)


def basket_sizes(baskets, out: Path):
    sizes = pd.Series([len(b) for b in baskets])
    counts = sizes.clip(upper=20).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values, color=BLUE, width=0.8)
    ax.set_xticks(range(1, 21))
    ax.set_xticklabels([str(i) for i in range(1, 20)] + ["20+"])
    ax.set_xlabel("Items in basket")
    ax.set_ylabel("Number of baskets")
    ax.set_title("How big are baskets?")
    ax.axvline(sizes.mean(), color=TEXT, lw=1, ls="--")
    ax.text(sizes.mean() + 0.2, counts.max() * 0.92, f"mean = {sizes.mean():.2f} items", color=TEXT, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _save(fig, out)


def rules_scatter(rules: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(rules["support"] * 100, rules["confidence"] * 100, c=rules["lift"], cmap=SEQ_BLUE,
                    s=28, edgecolor="white", linewidth=0.6, vmin=1, vmax=rules["lift"].quantile(0.98))
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Lift", color=TEXT_2)
    cb.outline.set_visible(False)
    picks = [rules.loc[rules["lift"].idxmax()], rules.loc[rules["confidence"].idxmax()],
             rules.loc[rules["support"].idxmax()]]
    for r, (dx, dy) in zip(picks, [(12, -16), (12, 2), (-10, 14)]):
        ax.annotate(f"{fmt(r.antecedents)} → {fmt(r.consequents)}\n(lift {r.lift:.1f}×, conf {r.confidence:.0%})",
                    (r.support * 100, r.confidence * 100), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color=TEXT, ha="right" if dx < 0 else "left",
                    arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.6))
    ax.set_xlabel("Support (% of baskets)")
    ax.set_ylabel("Confidence (%)")
    ax.set_title(f"{len(rules)} association rules, coloured by lift")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _save(fig, out)


def lift_matrix(onehot: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    X = onehot[items].values.astype(float)
    n = len(X)
    p = X.mean(0)
    joint = (X.T @ X) / n
    lift = joint / np.outer(p, p)
    np.fill_diagonal(lift, np.nan)
    return pd.DataFrame(lift, index=items, columns=items)


def lift_heatmap(onehot: pd.DataFrame, out: Path, n: int = 20):
    items = onehot.mean().sort_values(ascending=False).head(n).index.tolist()
    L = lift_matrix(onehot, items)
    # diverging: below 1 = bought together less than chance, above 1 = more
    cmap = LinearSegmentedColormap.from_list("div", ["#c43535", "#ec8a8a", "#efefef", "#84b9f3", "#1757ac"])
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(np.log2(L.values), cmap=cmap, vmin=-1.2, vmax=1.2)
    ax.set_xticks(range(n), items, rotation=60, ha="right", fontsize=8.5)
    ax.set_yticks(range(n), items, fontsize=8.5)
    for i in range(n):
        for j in range(n):
            v = L.values[i, j]
            if not np.isnan(v) and (v >= 1.8 or v <= 0.6):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(np.log2(v)) > 0.9 else TEXT)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=np.log2([0.5, 0.7, 1, 1.4, 2]))
    cb.ax.set_yticklabels(["0.5×", "0.7×", "1× (chance)", "1.4×", "2×"])
    cb.outline.set_visible(False)
    ax.set_title(f"Pairwise lift among the {n} most-bought products")
    _save(fig, out)


def affinity_graph(rules: pd.DataFrame, max_edges: int = 60) -> nx.DiGraph:
    pairs = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)]
    pairs = pairs.nlargest(max_edges, "lift")
    G = nx.DiGraph()
    for _, r in pairs.iterrows():
        a, c = next(iter(r.antecedents)), next(iter(r.consequents))
        G.add_edge(a, c, lift=r.lift, confidence=r.confidence, support=r.support)
    return G


def _main_component(G: nx.DiGraph) -> nx.Graph:
    U = G.to_undirected()
    return U.subgraph(max(nx.connected_components(U), key=len)).copy()


def affinity_network(rules: pd.DataFrame, onehot: pd.DataFrame, out: Path, max_edges: int = 60):
    U = _main_component(affinity_graph(rules, max_edges))
    pos = nx.kamada_kawai_layout(U)
    deg = dict(U.degree())
    hubs = set(sorted(deg, key=deg.get, reverse=True)[:5])
    sup = onehot.mean()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    lifts = np.array([d["lift"] for *_, d in U.edges(data=True)])
    nx.draw_networkx_edges(U, pos, ax=ax, width=0.6 + 1.6 * (lifts - lifts.min()) / (np.ptp(lifts) + 1e-9),
                           edge_color=GREY, alpha=0.8)
    nodes = list(U.nodes())
    nx.draw_networkx_nodes(U, pos, nodelist=nodes, ax=ax, node_size=[120 + 2200 * sup[n] for n in nodes],
                           node_color=[ORANGE if n in hubs else BLUE for n in nodes],
                           edgecolors="white", linewidths=1.5)
    for n, (x, y) in pos.items():
        ax.text(x, y - 0.045, n, ha="center", va="top", fontsize=7.5,
                color=TEXT, fontweight="bold" if n in hubs else "normal")
    ax.set_title("Product affinity network: strongest pairwise rules\nnode size = popularity, orange = 5 most-connected hubs")
    ax.axis("off")
    _save(fig, out)
    return hubs


def interactive_network(rules: pd.DataFrame, onehot: pd.DataFrame, out: Path, max_edges: int = 80):
    """A standalone, hoverable HTML network (plotly)."""
    import plotly.graph_objects as go

    G = _main_component(affinity_graph(rules, max_edges))
    pos = nx.kamada_kawai_layout(G)
    sup = onehot.mean()
    ex, ey = [], []
    for a, b in G.edges():
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    edge_trace = go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=GREY, width=1), hoverinfo="none")
    mx, my, mtext = [], [], []
    for a, b, d in G.edges(data=True):
        mx.append((pos[a][0] + pos[b][0]) / 2)
        my.append((pos[a][1] + pos[b][1]) / 2)
        mtext.append(f"{a} ↔ {b}<br>lift {d['lift']:.2f}× · confidence {d['confidence']:.0%}")
    mid_trace = go.Scatter(x=mx, y=my, mode="markers", marker=dict(size=12, opacity=0), hovertext=mtext,
                           hoverinfo="text")
    nodes = list(G.nodes())
    deg = dict(G.degree())
    node_trace = go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
        text=nodes, textposition="bottom center", textfont=dict(size=10, color=TEXT),
        marker=dict(size=[10 + 70 * sup[n] for n in nodes], color=BLUE, line=dict(color="white", width=2)),
        hovertext=[f"<b>{n}</b><br>in {sup[n]:.1%} of baskets<br>{deg[n]} strong links" for n in nodes],
        hoverinfo="text",
    )
    fig = go.Figure([edge_trace, mid_trace, node_trace])
    fig.update_layout(
        title="Product affinity network (hover nodes and links)", showlegend=False, template="plotly_white",
        xaxis=dict(visible=False), yaxis=dict(visible=False), height=750, margin=dict(l=10, r=10, t=50, b=10),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out, include_plotlyjs="cdn")


def evaluation_chart(results: dict, out: Path):
    methods = list(results)
    panels = [
        ("hit_rate@10", "All hidden items: hit rate @10 (%)", 100, "{:.1f}"),
        ("long_tail_hit_rate@10", "Long-tail items (outside top-10 sellers): hit rate @10 (%)", 100, "{:.1f}"),
        ("catalogue_coverage@5", "Catalogue coverage: distinct products ever recommended in a top-5", 1, "{:.0f}"),
    ]
    colors = [GREY, ORANGE, BLUE]
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.2))
    for ax, (key, title, scale, f) in zip(axes, panels):
        vals = [results[m][key] * scale for m in methods]
        ax.barh(methods[::-1], vals[::-1], color=colors[::-1][: len(methods)], height=0.62)
        for y, v in enumerate(vals[::-1]):
            ax.text(v + max(vals) * 0.01, y, f.format(v), va="center", fontsize=8.5, color=TEXT)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, max(vals) * 1.15)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"Offline test on {results[methods[0]]['n_test_baskets']:,} unseen baskets (one item hidden per basket)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    _save(fig, out)
