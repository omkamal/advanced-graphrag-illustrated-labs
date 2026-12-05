"""Draw the chapter's two data charts and print their numbers.

1. fig-13-07: GraphRAG-Bench, answer accuracy of plain RAG with
   a reranker against seven graph-based systems, per question
   level. PUBLISHED numbers, typed in from Table 3 of the paper
   (Xiang et al., ICLR 2026, arXiv 2506.05690v3). Nothing in
   this chart was measured by us, and the chart says so.
2. fig-13-09: this lab, score per question type and tokens per
   question for the three routes and the routed policy
   (outputs/eval_runs.json).

    python make_charts.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from common import OUT

FIGS = pathlib.Path(__file__).resolve().parents[2] / "figures/ch13"
INDIGO, SLATE, AMBER, DARK = "#6366F1", "#475569", "#F59E0B", "#1E293B"
for f in font_manager.findSystemFonts():
    if "/Inter-" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"],
                     "text.color": SLATE, "axes.labelcolor": SLATE,
                     "xtick.color": SLATE, "ytick.color": SLATE,
                     "axes.edgecolor": "#CBD5E1"})

LEVELS = ["Fact\nretrieval", "Complex\nreasoning",
          "Contextual\nsummarize", "Creative\ngeneration"]
# Answer accuracy (ACC, percent), generation model GPT-4o-mini.
BENCH = {
    "Novel": {
        "RAG + rerank": [60.92, 42.93, 51.30, 38.26],
        "MS-GraphRAG (local)": [49.29, 50.93, 64.40, 39.10],
        "HippoRAG": [52.93, 38.52, 48.70, 38.85],
        "HippoRAG 2": [60.14, 53.38, 64.10, 48.28],
        "LightRAG": [58.62, 49.07, 48.85, 23.80],
        "Fast-GraphRAG": [56.95, 48.55, 56.41, 46.18],
        "RAPTOR": [49.25, 38.59, 47.10, 38.01],
        "Lazy-GraphRAG": [51.65, 49.22, 58.29, 43.23],
    },
    "Medical": {
        "RAG + rerank": [64.73, 58.64, 65.75, 60.61],
        "MS-GraphRAG (local)": [38.63, 47.04, 41.87, 53.11],
        "HippoRAG": [56.14, 55.87, 59.86, 64.43],
        "HippoRAG 2": [66.28, 61.98, 63.08, 68.05],
        "LightRAG": [63.32, 61.32, 63.14, 67.91],
        "Fast-GraphRAG": [60.93, 61.73, 67.88, 65.93],
        "RAPTOR": [54.07, 53.20, 58.73, 62.38],
        "Lazy-GraphRAG": [60.25, 47.82, 57.28, 62.22],
    },
}


def bench_chart() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True)
    print("GraphRAG-Bench, answer accuracy (percent), from Table 3 "
          "of arXiv 2506.05690v3")
    print(f"{'corpus':8}{'level':22}{'RAG+rerank':>11}"
          f"{'best graph':>12}  {'which':20}{'graph systems above RAG'}")
    for ax, (corpus, rows) in zip(axes, BENCH.items()):
        rag = rows["RAG + rerank"]
        graph = {k: v for k, v in rows.items() if k != "RAG + rerank"}
        for i, level in enumerate(LEVELS):
            vals = sorted(((v[i], k) for k, v in graph.items()))
            best, who = vals[-1]
            above = sum(v > rag[i] for v, _ in vals)
            ax.bar(i, rag[i], width=0.5, color=INDIGO, zorder=2,
                   label="plain RAG + reranker" if i == 0 else None)
            ax.scatter([i + 0.38] * (len(vals) - 1),
                       [v for v, _ in vals[:-1]], s=22, color="white",
                       edgecolor=SLATE, linewidth=1.1, zorder=3,
                       label="a graph-based system" if i == 0
                       else None)
            ax.scatter([i + 0.38], [best], s=46, color=AMBER, zorder=4,
                       label="the best graph-based system"
                       if i == 0 else None)
            ax.text(i + 0.38, best + 2.2, who.replace(" (local)", ""),
                    ha="center", fontsize=6.6, color=DARK)
            ax.text(i, rag[i] - 4.2, f"{rag[i]:.0f}", ha="center",
                    fontsize=8, color="white", fontweight="bold",
                    zorder=5)
            print(f"{corpus:8}{level.replace(chr(10), ' '):22}"
                  f"{rag[i]:11.2f}{best:12.2f}  {who:20}"
                  f"{above} of {len(vals)}")
        ax.set_xticks([i + 0.19 for i in range(4)], LEVELS, fontsize=8)
        ax.set_xlim(-0.5, 3.9)
        ax.set_ylim(0, 80)
        ax.set_title(f"{corpus} corpus", fontsize=10.5, color=DARK,
                     fontweight="bold")
        ax.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, labelsize=8)
    axes[0].set_ylabel("answer accuracy (%)", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.045))
    fig.suptitle("GraphRAG-Bench: where a graph pays, and for whom",
                 fontsize=12.5, color=DARK, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, "Published results, not measured in this "
             "book: Xiang et al., ICLR 2026, Table 3 "
             "(generator GPT-4o-mini).", ha="center", fontsize=7.6,
             color=SLATE, style="italic")
    fig.tight_layout(rect=(0, 0.11, 1, 1.0))
    fig.savefig(FIGS / "fig-13-07-bench-verdict.png", dpi=300,
                facecolor="white")
    plt.close(fig)
    for corpus, rows in BENCH.items():
        print(f"mean ACC over the four levels, {corpus}: " + ", ".join(
            f"{k} {sum(v) / 4:.2f}" for k, v in sorted(
                rows.items(), key=lambda kv: -sum(kv[1]))))
    both = {k: (sum(BENCH["Novel"][k]) + sum(BENCH["Medical"][k])) / 8
            for k in BENCH["Novel"]}
    print("mean ACC over both corpora (eight numbers each): "
          + ", ".join(f"{k} {v:.2f}" for k, v in sorted(
              both.items(), key=lambda kv: -kv[1])))


def lab_chart() -> None:
    runs = json.loads((OUT / "eval_runs.json").read_text())
    policies = ["vector", "graph", "sweep", "routed"]
    types = ["lookup", "relational", "overview"]

    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs)

    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.8),
                               gridspec_kw={"width_ratios": [1.7, 1]})
    shades = ["#C7D2FE", "#818CF8", "#4338CA"]
    for j, t in enumerate(types):
        vals = [mean(r["score"] for r in runs
                     if r["policy"] == p and r["type"] == t)
                for p in policies]
        xs = [i + (j - 1) * 0.26 for i in range(len(policies))]
        a.bar(xs, vals, width=0.24, color=shades[j], label=t, zorder=2)
        for x, v in zip(xs, vals):
            a.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.8)
    a.set_xticks(range(len(policies)), policies, fontsize=9)
    a.set_ylim(0, 1.3)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_ylabel("mean score (0 to 1)", fontsize=9)
    a.set_title("Score by kind of question", fontsize=10.5,
                color=DARK, fontweight="bold")
    a.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    toks = [mean(r["tokens"] for r in runs if r["policy"] == p)
            for p in policies]
    b.bar(policies, toks, width=0.55, zorder=2,
          color=[INDIGO, INDIGO, INDIGO, AMBER])
    for i, v in enumerate(toks):
        b.text(i, v + 60, f"{v:,.0f}", ha="center", fontsize=8,
               color=DARK)
    b.set_ylim(0, max(toks) * 1.15)
    b.set_ylabel("tokens per question", fontsize=9)
    b.set_title("What each answer costs", fontsize=10.5, color=DARK,
                fontweight="bold")
    for ax in (a, b):
        ax.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, labelsize=8.5)
    n = max(r["run"] for r in runs)
    fig.suptitle(f"Three routes and a router on 24 contracts "
                 f"(12 questions, {n} runs)", fontsize=12.5,
                 color=DARK, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, "Measured in this chapter's lab with "
             "gpt-6-luna, 4 December 2026 "
             "(outputs/evaluate.txt).", ha="center", fontsize=7.6,
             color=SLATE, style="italic")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIGS / "fig-13-09-lab-routes.png", dpi=300,
                facecolor="white")
    plt.close(fig)
    print("\nwrote fig-13-07-bench-verdict.png and "
          "fig-13-09-lab-routes.png")


if __name__ == "__main__":
    bench_chart()
    lab_chart()
