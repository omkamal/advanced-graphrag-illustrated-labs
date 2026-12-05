"""Step 5 - draw the chapter's charts from the measured numbers.

Reads outputs/budget_sweep.json and outputs/eager_baseline.json, rebuilds
the concept graph (free), and writes four PNG files to figures/ch08/.

Run:  python 05_charts.py
"""

import asyncio
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

from common import FIGS, OUT  # noqa: E402
from lazy_itk import build_index, models  # noqa: E402

INDIGO, INDIGO_DARK = "#6366F1", "#4F46E5"
SLATE, SLATE_LIGHT = "#475569", "#94A3B8"
AMBER, EMERALD, SKY = "#F59E0B", "#10B981", "#0EA5E9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "text.color": SLATE, "axes.labelcolor": SLATE,
    "xtick.color": SLATE, "ytick.color": SLATE,
    "axes.edgecolor": SLATE_LIGHT, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def chart_index_bill(eager: dict, lazy_embed_tokens: int) -> None:
    """Chat-model tokens spent before the first question, three ways."""
    names = ["LazyGraphRAG-style index\n(noun phrases, no LLM)",
             "graphrag 3.3.0, --method fast\n(NLP graph, LLM reports)",
             "graphrag 3.3.0, --method standard\n(LLM graph, LLM reports)"]
    values = [0, eager["index_fast"]["chat_tokens"],
              eager["index_standard"]["chat_tokens"]]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    bars = ax.barh(names, values, color=[AMBER, INDIGO, INDIGO], height=0.5)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + max(values) * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{value:,}", va="center", fontweight="bold")
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_xlabel("chat-model tokens spent at index time "
                  "(48 articles, gpt-4o-mini)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{int(v / 1000)}k")
    ax.grid(axis="x", color=SLATE_LIGHT, alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.savefig(FIGS / "fig-08-06-index-bill-measured.png")
    plt.close(fig)


def chart_budget(sweep: dict) -> None:
    """What the dial buys: articles found, and tokens paid, per budget."""
    rows = sweep["rows"]
    budgets = [int(r["budget"]) for r in rows]
    spots = range(len(budgets))
    total = sweep["relevant_total"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3.3))

    left.plot(spots, [r["vector_hits"] for r in rows], color=SLATE_LIGHT,
              linestyle="--", marker="s", markersize=5, linewidth=2,
              label="top-k by embedding only (no tests)")
    left.plot(spots, [r["hits"] for r in rows], color=INDIGO, marker="o",
              markersize=7, linewidth=2,
              label="budgeted lazy search (median, range of 5 runs)")
    left.vlines(list(spots), [min(r["hits_all"]) for r in rows],
                [max(r["hits_all"]) for r in rows], color=INDIGO_DARK,
                linewidth=5, alpha=0.3)
    for x, r in zip(spots, rows):
        left.annotate(f"{int(r['hits'])}", (x, r["hits"]),
                      textcoords="offset points", xytext=(9, -13),
                      ha="left", fontweight="bold")
    left.axhline(total, color=AMBER, linewidth=1.2)
    left.text(0, total + 0.5, f"all {total} relevant articles",
              color=SLATE, fontsize=9)
    left.set_xticks(list(spots), budgets)
    left.set_ylim(0, total + 3)
    left.set_xlabel("relevance-test budget")
    left.set_ylabel("relevant articles found")
    left.legend(frameon=False, loc="lower right", fontsize=7.5)

    tests = [r["test_tokens"] for r in rows]
    rest = [r["chat_in"] + r["chat_out"] - r["test_tokens"] for r in rows]
    right.bar(spots, rest, color=SLATE_LIGHT, width=0.55,
              label="refine + map + reduce", edgecolor="white")
    right.bar(spots, tests, bottom=rest, color=INDIGO, width=0.55,
              label="relevance tests", edgecolor="white")
    for x, r in zip(spots, rows):
        chat = r["chat_in"] + r["chat_out"]
        right.text(x, chat + 350, f"{chat / 1000:.1f}k", ha="center",
                   fontweight="bold")
    right.set_xticks(list(spots), budgets)
    right.set_ylim(0, max(a + b for a, b in zip(tests, rest)) * 1.18)
    right.set_xlabel("relevance-test budget")
    right.set_ylabel("chat tokens per question")
    right.set_yticks([0, 5000, 10000, 15000, 20000])
    right.yaxis.set_major_formatter(lambda v, _: f"{int(v / 1000)}k")
    right.legend(frameon=False, loc="upper left", fontsize=8.5)

    fig.tight_layout(w_pad=3)
    fig.savefig(FIGS / "fig-08-13-budget-dial-measured.png")
    plt.close(fig)


def chart_total_cost(sweep: dict, eager: dict) -> None:
    """Cumulative dollars after N questions: eager line against lazy lines."""
    eager_index = eager["index_standard"]["dollars"]
    eager_query = eager["query_global"]["dollars"]
    by_budget = {int(r["budget"]): r["dollars"] for r in sweep["rows"]}
    questions = list(range(0, 101))
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.plot(questions, [eager_index + n * eager_query for n in questions],
            color=SLATE, linewidth=2,
            label="eager: standard index, then global search")
    for budget, colour in ((32, INDIGO), (16, AMBER)):
        ax.plot(questions, [n * by_budget[budget] for n in questions],
                color=colour, linewidth=2,
                label=f"lazy: no index bill, budget {budget}")
    gap = by_budget[32] - eager_query
    if gap > 0:
        n_star = eager_index / gap
        if n_star <= questions[-1]:
            y_star = n_star * by_budget[32]
            ax.plot([n_star], [y_star], "o", color=INDIGO_DARK, markersize=7)
            ax.annotate(f"break-even at about {n_star:.0f} questions",
                        (n_star, y_star), textcoords="offset points",
                        xytext=(-12, 14), ha="right")
    ax.set_xlabel("questions asked")
    ax.set_ylabel("total spend (US dollars)")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:.2f}")
    ax.grid(color=SLATE_LIGHT, alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(FIGS / "fig-08-14-total-cost-measured.png")
    plt.close(fig)


def chart_concept_graph(graph) -> None:
    """The pruned concept graph, coloured by top-level community."""
    palette = [INDIGO, AMBER, EMERALD, SKY, SLATE, SLATE_LIGHT]
    kept = graph.graph
    top = {c: graph.community_of(c, 0) for c in kept.nodes}
    order = sorted(set(top.values()))
    colour = {cid: palette[i % len(palette)] for i, cid in enumerate(order)}
    # One ring of concepts per community, the rings set on a wide ellipse.
    layout, anchor, ax_labels = {}, {}, []
    for i, cid in enumerate(order):
        angle = 2 * math.pi * i / len(order) + math.pi / 2
        centre = (5.8 * math.cos(angle), 2.9 * math.sin(angle))
        ax_labels.append((centre, cid))
        nodes = sorted(n for n in kept.nodes if top[n] == cid)
        for j, node in enumerate(nodes):
            turn = 2 * math.pi * j / len(nodes)
            layout[node] = (centre[0] + 0.78 * math.cos(turn),
                            centre[1] + 0.78 * math.sin(turn))
            anchor[node] = (math.cos(turn), math.sin(turn))
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    widths = [0.4 + 0.45 * w for _, _, w in kept.edges(data="weight")]
    nx.draw_networkx_edges(kept, layout, ax=ax, width=widths,
                           edge_color=SLATE_LIGHT, alpha=0.55)
    nx.draw_networkx_nodes(
        kept, layout, ax=ax, node_size=120, linewidths=1.5,
        edgecolors="white", node_color=[colour[top[n]] for n in kept.nodes],
    )
    for node, (x, y) in layout.items():
        dx, dy = anchor[node]
        side = "left" if dx > 0.3 else "right" if dx < -0.3 else "center"
        ax.text(x + 0.16 * dx, y + 0.3 * dy, node, ha=side, va="center",
                fontsize=7.5, color=SLATE)
    for (x, y), cid in ax_labels:       # name each ring at its centre
        ax.text(x, y, cid, ha="center", va="center", fontsize=10,
                fontweight="bold", color=SLATE,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_axis_off()
    ax.margins(0.16)
    fig.savefig(FIGS / "fig-08-05-concept-graph-measured.png")
    plt.close(fig)


async def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    sweep = json.loads((OUT / "budget_sweep.json").read_text())
    eager = json.loads((OUT / "eager_baseline.json").read_text())
    _, embedder = models()
    _, _, graph, _, _ = await build_index(embedder)
    chart_index_bill(eager, 0)
    chart_budget(sweep)
    chart_total_cost(sweep, eager)
    chart_concept_graph(graph)
    for path in sorted(FIGS.glob("*measured*")):
        print("wrote", path.name)


if __name__ == "__main__":
    asyncio.run(main())
