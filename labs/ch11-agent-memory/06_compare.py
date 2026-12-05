"""Side by side: what each memory returned, what the agent then said,
and what each cost in tokens. Also draws the chapter's token chart.

Run after scripts 01, 02, 04 and 05:  .venv/bin/python 06_compare.py
Output: outputs/06_compare.txt, outputs/compare.json,
        ../../figures/ch11/fig-11-16-lab-tokens.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openai import OpenAI

import meter
from common import HERE, LLM_MODEL, OUT, Tee, load_conversation

meter.install()
say = Tee("06_compare.txt")
convo = load_conversation()
g_write = json.loads((OUT / "graphiti_write.json").read_text())
g_query = json.loads((OUT / "graphiti_query.json").read_text())
m_now = json.loads((OUT / "mem0_current.json").read_text())
m_old = json.loads((OUT / "mem0_classic.json").read_text())


def context(system: str, qid: str) -> str:
    """The top-4 lines each memory returned for one question."""
    if system == "graphiti":
        return "\n".join(f"- {a['fact']} (true from {a['valid_at']} "
                         f"to {a['invalid_at']})"
                         for a in g_query["answers"][qid])
    if system == "mem0":
        return "\n".join(f"- {a['memory']}" for a in m_now["answers"][qid])
    hit = m_old["answers"][qid]
    lines = [f"- {text}" for text in hit["memories"]]
    lines += [f"- ({r['source']}) -{r['relationship']}-> "
              f"({r['destination']})" for r in hit["relations"][:3]]
    return "\n".join(lines)


def ask(llm, memory: str, question: str) -> str:
    reply = llm.chat.completions.create(
        model=LLM_MODEL, temperature=0,
        messages=[{"role": "system", "content": (
            "Answer in at most eight words, using only the MEMORY lines. "
            "Today is 2026-12-04. A dash as an end date means still true. "
            "If the memory does not say, answer 'not in memory'.\n\n"
            f"MEMORY\n{memory}")},
            {"role": "user", "content": question}])
    return reply.choices[0].message.content.strip()


llm = OpenAI()
systems = [("graphiti", "Graphiti 0.32.1"), ("mem0", "Mem0 2.2.1"),
           ("classic", "Mem0 1.0.11 + graph")]
answers = {}
with meter.phase("answer"):
    for q in convo["questions"]:
        say(f"{q['id']}  {q['text']}   (expected: {q['expect_now']})")
        for key, label in systems:
            reply = ask(llm, context(key, q["id"]), q["text"])
            verdict = ("ok" if any(term in reply.lower()
                                   for term in q["accept"]) else "MISS")
            answers.setdefault(q["id"], {})[key] = [reply, verdict]
            say(f"  {label:<21}{verdict:<5}{reply}")
        say()


def tokens(report: dict, phase: str) -> tuple:
    llm_use = report["meter"].get(phase, {}).get("llm", {})
    emb = report["meter"].get(phase, {}).get("embedding", {})
    return (llm_use.get("calls", 0), llm_use.get("input_tokens", 0),
            llm_use.get("output_tokens", 0), emb.get("input_tokens", 0))


rows = [("Graphiti 0.32.1", tokens(g_write, "write"),
         tokens(g_query, "query")),
        ("Mem0 2.2.1", tokens(m_now, "write"), tokens(m_now, "query")),
        ("Mem0 1.0.11 + graph", tokens(m_old, "write"),
         tokens(m_old, "query"))]
say("tokens for 6 conversation turns (write) and 5 questions (query)")
say(f"{'system':<21}{'write: calls':>13}{'in':>8}{'out':>7}"
    f"{'query: calls':>14}{'in':>6}{'out':>5}{'embed':>7}")
for label, w, q in rows:
    say(f"{label:<21}{w[0]:>13}{w[1]:>8}{w[2]:>7}"
        f"{q[0]:>14}{q[1]:>6}{q[2]:>5}{q[3]:>7}")
say()
say(f"stored: Graphiti {g_write['edges']} facts on {g_write['nodes']} "
    f"entities; Mem0 2.2.1 {m_now['memories']} memories; Mem0 1.0.11 "
    f"{m_old['memories']} memories + {len(m_old['graph'])} graph edges")

# --- the chart ---------------------------------------------------------------
INDIGO, SLATE, AMBER = "#6366F1", "#475569", "#F59E0B"
labels = ["Graphiti\n0.32.1", "Mem0\n2.2.1", "Mem0 1.0.11\n+ graph"]
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
write_tokens = [w[1] + w[2] for _, w, _ in rows]
bars = left.bar(labels, write_tokens, color=INDIGO, width=0.55)
left.bar_label(bars, labels=[f"{v:,}" for v in write_tokens], color=SLATE,
               padding=3)
left.set_title("LLM tokens to write 6 turns", color=SLATE, fontsize=11)
left.set_ylim(0, max(write_tokens) * 1.18)
query_tokens = [q[1] + q[2] for _, _, q in rows]
bars = right.bar(labels, query_tokens, width=0.55,
                 color=[INDIGO, INDIGO, AMBER])
right.bar_label(bars, labels=[f"{v:,}" for v in query_tokens], color=SLATE,
                padding=3)
right.set_title("LLM tokens to search 5 questions", color=SLATE,
                fontsize=11)
right.set_ylim(0, max(max(query_tokens), 1) * 1.18)
for axis in (left, right):
    axis.tick_params(colors=SLATE, labelsize=9)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(SLATE)
fig.tight_layout()
figure = HERE.parent.parent / "figures" / "ch11" / "fig-11-16-lab-tokens.png"
fig.savefig(figure, dpi=300, facecolor="white")
say(f"chart written to figures/ch11/{figure.name}")

(OUT / "compare.json").write_text(json.dumps({
    "answers": answers,
    "tokens": {label: {"write": w, "query": q} for label, w, q in rows},
    "answer_meter": meter.snapshot()}, indent=2))
say.save()
