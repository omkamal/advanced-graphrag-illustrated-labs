"""Chapter 10: chart of LLM tokens per episode, split by write-path stage.

Reads outputs/token_usage.json (written by graphiti_story.py) and saves
figures/ch10/fig-10-15-write-path-tokens.png in the book's chart style.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "figures" / "ch10" / "fig-10-15-write-path-tokens.png"
INDIGO, INDIGO_LIGHT = "#6366F1", "#C7D2FE"
SLATE, SLATE_LIGHT, AMBER = "#475569", "#94A3B8", "#F59E0B"

STAGES = [  # (prompt name in the library, label, colour)
    ("extract_nodes.extract_text", "extract entities", INDIGO),
    ("extract_edges.edge", "extract facts and their dates", INDIGO_LIGHT),
    ("dedupe_nodes.nodes", "match entities to existing ones", SLATE_LIGHT),
    ("dedupe_edges.resolve_edge",
     "compare facts: duplicate or contradiction?", AMBER),
]
LABELS = {
    "wiki-leadership-page": "Episode 1\nwiki page\n(nothing to compare)",
    "march-announcement": "Episode 2\nMarch announcement\n(closes an edge)",
    "september-board-seat": "Episode 3\nboard seat\n(coexists)"}

report = json.loads((HERE / "outputs" / "token_usage.json").read_text())
episodes = report["per_episode"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "text.color": SLATE, "axes.labelcolor": SLATE,
                     "xtick.color": SLATE, "ytick.color": SLATE})
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
bottoms = [0] * len(episodes)
for prompt, label, colour in STAGES:
    heights = [ep["by_prompt"].get(prompt, {"input_tokens": 0,
                                            "output_tokens": 0})
               for ep in episodes]
    heights = [h["input_tokens"] + h["output_tokens"] for h in heights]
    ax.bar(range(len(episodes)), heights, bottom=bottoms, width=0.55,
           color=colour, edgecolor="white", linewidth=1.5, label=label)
    bottoms = [b + h for b, h in zip(bottoms, heights)]
for x, (ep, total) in enumerate(zip(episodes, bottoms)):
    ax.text(x, total + 120, f"{total:,} tokens\n{ep['llm_calls']} LLM calls",
            ha="center", va="bottom", fontsize=9, color=SLATE)
ax.set_xticks(range(len(episodes)))
ax.set_xticklabels([LABELS[ep["episode"]] for ep in episodes], fontsize=9)
ax.set_ylabel("LLM tokens (input + output)")
ax.set_ylim(0, max(bottoms) * 1.22)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color(SLATE_LIGHT)
ax.yaxis.grid(True, color="#E2E8F0", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2,
          bbox_to_anchor=(0.5, -0.24))
ax.set_title(f"What one write costs: {report['library']}, "
             f"{report['llm_model']}", fontsize=11, color="#1E293B",
             loc="left", pad=12)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print("saved", OUT.relative_to(HERE.parents[1]))
