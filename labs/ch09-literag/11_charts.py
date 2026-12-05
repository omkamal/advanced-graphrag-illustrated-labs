"""Draw the chapter's charts from measured numbers (and, where labelled,
from numbers reported in the paper). Output: figures/ch09/*.png, 300 dpi.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INDIGO, SLATE, AMBER, LIGHT = "#6366F1", "#475569", "#F59E0B", "#C7D2FE"
OUT = Path("../../figures/ch09")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": SLATE, "axes.labelcolor": SLATE,
                     "xtick.color": SLATE, "ytick.color": SLATE,
                     "axes.edgecolor": SLATE, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 300})
mean = lambda xs: sum(xs) / len(xs)


def bars(ax, labels, values, hi=(), fmt="{:,.0f}", log=False):
    colors = [AMBER if lab in hi else INDIGO for lab in labels]
    ax.barh(labels[::-1], values[::-1], color=colors[::-1])
    if log:
        ax.set_xscale("log")
    for y, v in enumerate(values[::-1]):
        ax.text(v, y, " " + fmt.format(v), va="center", color=SLATE)
    ax.margins(x=0.22)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# 1-2. Our harness on the Saffron corpus -------------------------------
rows = json.load(open("outputs/08_results.json"))
by = defaultdict(list)
for r in rows:
    by[r["system"]].append(r)
names = {"vector_rag_top5": "Vector RAG (top 5)",
         "literag_official_default": "LiteRAG (official)",
         "literag_official_recalibrated": "LiteRAG (recalibrated)",
         "mini_literag_book": "mini-LiteRAG (book)",
         "graphrag_local": "GraphRAG Local",
         "graphrag_global": "GraphRAG Global",
         "graphrag_drift": "GraphRAG DRIFT (3 q.)"}
labels = [names[s] for s in by]
lite = [v for k, v in names.items() if "iterag" in k.lower()]
tok = [mean([r["prompt_tokens"] + r["completion_tokens"] for r in by[s]])
       for s in by]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
bars(ax, labels, tok, hi=lite, log=True)
ax.set_xlabel("tokens per question (log scale), gpt-4o-mini, measured")
save(fig, "fig-09-14-lab-tokens.png")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
bars(a1, labels, [mean([r["latency_s"] for r in by[s]]) for s in by],
     hi=lite, fmt="{:.1f} s", log=True)
a1.set_xlabel("seconds per question (log scale)")
bars(a2, labels, [1000 * mean([r["cost_usd"] for r in by[s]]) for s in by],
     hi=lite, fmt="{:.2f}", log=True)
a2.set_yticklabels([])
a2.set_xlabel("US dollars per 1,000 questions (log scale)")
save(fig, "fig-09-15-lab-latency-cost.png")

# 3. Adaptive threshold ------------------------------------------------
th = json.load(open("outputs/04_adaptive_threshold.json"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
lab = [t["label"] for t in th]
bars(a1, lab, [t["tau"] for t in th], fmt="{:.3f}")
a1.set_xlabel("dynamic threshold (tau_dyn)")
a1.set_xlim(0, 0.6)
bars(a2, lab, [t["kept"] for t in th], hi=lab, fmt="{:d}")
a2.set_yticklabels([])
a2.set_xlabel("graph nodes kept")
save(fig, "fig-09-07-threshold-moves.png")

# 4. Hub penalty sweep -------------------------------------------------
hp = json.load(open("outputs/06_hub_penalty.json"))
fig, ax = plt.subplots(figsize=(6.5, 3.2))
x = [f"{h['delta']:.2f}" for h in hp]
ax.bar(x, [h["tokens"] for h in hp],
       color=[AMBER if h["delta"] == 0.05 else INDIGO for h in hp])
for i, h in enumerate(hp):
    ax.text(i, h["tokens"], f"{h['tokens']:,}\n{h['nodes']} nodes",
            ha="center", va="bottom", color=SLATE)
ax.set_ylim(0, max(h["tokens"] for h in hp) * 1.25)
ax.set_xlabel("hub-penalty strength (delta); paper default 0.05 in amber")
ax.set_ylabel("context tokens")
save(fig, "fig-09-09-hub-penalty-sweep.png")

# 5. Embedding scale ---------------------------------------------------
sc = json.load(open("outputs/10_embedding_scale.json"))
fig, ax = plt.subplots(figsize=(7, 3.2))
edges = [i / 40 for i in range(40)]
styles = ((AMBER, "-"), (INDIGO, "-"), (INDIGO, "--"))
for (name, d), (color, ls) in zip(sc.items(), styles):
    total = sum(d["hist"])
    ax.step(edges, [h / total for h in d["hist"]], where="post",
            color=color, lw=2, ls=ls,
            label=name.replace(", shipped", "").replace(", script 09", ""))
    ax.axvline(d["median"], color=color, ls=":", lw=1)
ax.set_xlabel("cosine similarity between a text chunk and an entity")
ax.set_ylabel("share of pairs")
ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.set_xlim(0, 1.45)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
save(fig, "fig-09-13-embedding-scale.png")

# 6. DistComp D40 with the official engine -----------------------------
d40 = json.load(open("outputs/09_distcomp40.json"))
by = defaultdict(list)
for r in d40:
    by[r["system"]].append(r)
names = {"vector_rag_top5": "Vector RAG (top 5)",
         "literag_repo_config": "LiteRAG, repo config",
         "literag_budget_2000": "LiteRAG, 2,000 budget",
         "literag_budget_2000_recal": "LiteRAG, 2,000 + recal."}
labels = [names[s] for s in by]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.0))
bars(a1, labels, [mean([r["prompt_tokens"] + r["completion_tokens"]
                        for r in by[s]]) for s in by], hi=labels[1:])
a1.set_xlabel("tokens per question")
bars(a2, labels, [mean([r["judge"] for r in by[s]]) for s in by],
     hi=labels[1:], fmt="{:.3f}")
a2.set_yticklabels([])
a2.set_xlim(0, 1.15)
a2.set_xlabel("judge score (0-1), 32 questions")
save(fig, "fig-09-16-distcomp40.png")

# 7-8. Numbers REPORTED IN THE PAPER (Tables 1 and 3), redrawn ----------
paper = [("LiteRAG", 2291), ("LinearRAG", 3077), ("GraphRAG Basic", 4599),
         ("GraphRAG Local", 7866), ("HiRAG Local", 14296),
         ("LightRAG Hybrid", 20567), ("GraphRAG Global", 643909),
         ("GraphRAG DRIFT", 6441013)]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
bars(ax, [p[0] for p in paper], [p[1] for p in paper], hi=("LiteRAG",),
     log=True)
ax.set_xlabel("tokens per query, DistComp D1280 (log scale), as reported")
save(fig, "fig-09-12-paper-tokens.png")

abl = [("LiteRAG (full)", 2291, 0.798), ("Semantic-only anchors", 2103, 0.761),
       ("Raw subgraph context", 3622, 0.780), ("No hub penalty", 4522, 0.789),
       ("Fixed-hop expansion", 7979, 0.787)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.0))
bars(a1, [a[0] for a in abl], [a[1] for a in abl], hi=("LiteRAG (full)",))
a1.set_xlabel("tokens per query, as reported")
bars(a2, [a[0] for a in abl], [a[2] for a in abl], hi=("LiteRAG (full)",),
     fmt="{:.3f}")
a2.set_yticklabels([])
a2.set_xlim(0, 1.0)
a2.set_xlabel("overall quality (Q_total), as reported")
save(fig, "fig-09-11-paper-ablation.png")
