"""Part (b), step 4: draw the lab's charts from the measured numbers.

Reads outputs/results.json and outputs/build_stats.json (written by steps
3 and 5) and the bipartite graph of step 2. No API calls.
"""
import contextlib
import io
import json
import pathlib
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import networkx as nx             # noqa: E402

from common import HERE, OUT      # noqa: E402

FIG = HERE.parent.parent / "figures" / "ch12"
FIG.mkdir(parents=True, exist_ok=True)
INDIGO, SLATE, AMBER, LIGHT = "#6366F1", "#475569", "#F59E0B", "#CBD5E1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": SLATE, "axes.labelcolor": SLATE,
                     "axes.edgecolor": LIGHT, "xtick.color": SLATE,
                     "ytick.color": SLATE})

res = json.loads((OUT / "results.json").read_text())
build = json.loads((OUT / "build_stats.json").read_text())
n = res["n_questions"]
NAMES = {
    "vector": "Plain vector RAG\n(top-2 documents)",
    "triples": "Binary triples\n(retrieved, k=5)",
    "triples_all": "Binary triples\n(the whole graph)",
    "hyperedges": "Hyperedges only\n(lean build, k=5)",
    "hypergraphrag": "HyperGraphRAG\n(lean build, k=5)",
    "shipped": "HyperGraphRAG\n(as shipped, k=60)",
}


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# --- chart 1: prompt tokens per question, and how many were answered ----
methods = list(NAMES)[::-1]
plan = [res["methods"][m]["plan_tokens"] / n for m in methods]
ans = [res["methods"][m]["answer_tokens"] / n for m in methods]
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.barh(range(len(methods)), ans, color=INDIGO,
        label="answer prompt (question + retrieved context)")
ax.barh(range(len(methods)), plan, left=ans, color=AMBER,
        label="query-analysis prompt (library's extraction prompt)")
for i, m in enumerate(methods):
    total = plan[i] + ans[i]
    ax.text(total + 120, i, f"{total:,.0f} tokens   "
            f"{res['methods'][m]['correct']}/{n} correct", va="center")
ax.set_yticks(range(len(methods)), [NAMES[m] for m in methods])
ax.set_xlim(0, max(p + a for p, a in zip(plan, ans)) * 1.42)
ax.set_xlabel("LLM prompt tokens per question (mean of 8 questions)")
ax.legend(frameon=False, loc="upper right", fontsize=10)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "fig-12-16-lab-tokens-per-question.png", dpi=300,
            facecolor="white")

# --- chart 2: what the index costs to build ------------------------------
rows = [
    ("Plain vector RAG", res["build"]["vector"]["prompt"], "6 vectors"),
    ("Binary triples", res["build"]["triples"]["prompt"],
     f"{len(res['triples'])} triples"),
    ("HyperGraphRAG\n(lean: no gleaning)",
     build["lean"]["llm_prompt_tokens"] + build["lean"]["embedding_tokens"],
     f"{build['lean']['hyperedges']} hyperedges"),
    ("HyperGraphRAG\n(as shipped)",
     build["shipped"]["llm_prompt_tokens"]
     + build["shipped"]["embedding_tokens"],
     f"{build['shipped']['hyperedges']} hyperedges"),
]
fig, ax = plt.subplots(figsize=(9, 4.2))
bars = ax.bar([r[0] for r in rows], [r[1] for r in rows],
              color=[INDIGO, INDIGO, INDIGO, AMBER], width=0.6)
for bar, (_, tokens, note) in zip(bars, rows):
    ax.text(bar.get_x() + bar.get_width() / 2, tokens * 1.15,
            f"{tokens:,}\n({note})", ha="center", va="bottom")
ax.set_yscale("log")
ax.set_ylim(100, 1_500_000)
ax.set_ylabel("input tokens to index 290 words\n(log scale)")
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "fig-12-15-lab-index-tokens.png", dpi=300,
            facecolor="white")

# --- chart 3: the bipartite store of step 2, drawn ----------------------
with contextlib.redirect_stdout(io.StringIO()):
    B = runpy.run_path(str(pathlib.Path(HERE) / "02_hypergraph_as_bipartite.py"))["B"]
hyper = [v for v, d in B.nodes(data=True) if d["role"] == "hyperedge"]
ents = sorted((v for v, d in B.nodes(data=True) if d["role"] == "entity"),
              key=lambda e: (-B.degree(e), e))
pos = {h: (1.0, 1 - i / (len(hyper) - 1)) for i, h in enumerate(hyper)}
pos.update({e: (0.0, 1 - i / (len(ents) - 1)) for i, e in enumerate(ents)})
fig, ax = plt.subplots(figsize=(9, 6.2))
star = "h1"                                   # the joint filing
nx.draw_networkx_edges(B, pos, ax=ax, edge_color=LIGHT, width=1.0)
nx.draw_networkx_edges(B, pos, ax=ax, edgelist=list(B.edges(star)),
                       edge_color=AMBER, width=2.4)
nx.draw_networkx_nodes(B, pos, nodelist=ents, node_color="white",
                       edgecolors=INDIGO, linewidths=1.6, node_size=150,
                       ax=ax)
nx.draw_networkx_nodes(B, pos, nodelist=hyper, node_shape="s",
                       node_color=[AMBER if h == star else INDIGO
                                   for h in hyper], node_size=330, ax=ax)
for e in ents:
    ax.text(-0.03, pos[e][1], e, ha="right", va="center", fontsize=10)
for h in hyper:
    ax.text(1.04, pos[h][1], f"{h}  (arity {B.degree(h)})", ha="left",
            va="center", fontsize=10)
ax.text(0.0, 1.07, "ENTITY NODES", ha="center", fontweight="bold")
ax.text(1.0, 1.07, "HYPEREDGE NODES", ha="center", fontweight="bold")
ax.set_xlim(-0.55, 1.4)
ax.set_ylim(-0.05, 1.12)
ax.axis("off")
fig.tight_layout()
fig.savefig(FIG / "fig-12-05-bipartite-store-lab.png", dpi=300,
            facecolor="white")
print("charts written to", FIG)
