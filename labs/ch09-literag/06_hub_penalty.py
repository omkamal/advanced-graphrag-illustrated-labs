"""(d) Community-aware hub penalization (Eq. 6-7).

P_hub(u, v) = 1 / (1 + delta * ln(1 + deg v) * omega),
omega = 1 - kappa if u and v share a community, else 1.
"""
import json

import tiktoken

from miniliterag import DELTA, KAPPA, MiniLiteRAG

rag = MiniLiteRAG()
enc = tiktoken.get_encoding("o200k_base")
hub = "ORION EVENT BUS"
print(f"delta = {DELTA}, kappa = {KAPPA}\n")
print(f"{'step u -> v':46s} deg(v) same C?  P_hub")
for u, v in [("SLOT BOOKING SERVICE", hub),
             ("SENTINEL FRAUD SCORER", hub),
             (hub, "CATALOG SERVICE"),
             ("LEDGER DB", "STORAGE RELIABILITY TEAM")]:
    assert rag.G.has_edge(u, v), f"{u} -> {v} is not an edge"
    same = rag.G.nodes[u]["community"] == rag.G.nodes[v]["community"]
    print(f"{u + ' -> ' + v:46s} {rag.G.degree[v]:5d}  {str(same):6s} "
          f"{rag.p_hub(u, v):.3f}")

QUESTION = "Which systems react after an order is placed?"
print(f"\nquestion: {QUESTION}")
print(f"{'delta':>6s}  hub kept?  nodes kept  context tokens")
rows = []
for delta in (0.0, 0.05, 0.10, 0.20):
    out = rag.retrieve(QUESTION, delta=delta)
    kept = {r[0] for r in out["ranked"]}
    toks = len(enc.encode(out["context"]))
    rows.append({"delta": delta, "nodes": len(kept), "tokens": toks,
                 "hub": hub in kept})
    print(f"{delta:6.2f}  {str(hub in kept):9s}  {len(kept):10d}  {toks:14d}")
json.dump(rows, open("outputs/06_hub_penalty.json", "w"), indent=1)
