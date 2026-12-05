"""(b) Phase 2 from scratch: threshold-gated expansion (Eq. 4-5).

A breadth-first walk from each anchor. Each neighbour gets a traversal
relevance R = S_sem * d**k * P_hub and is kept only if R >= tau_dyn.
"""
from miniliterag import MiniLiteRAG

QUESTION = ("Checkout cannot take payments because Ledger DB writes are "
            "failing. Who is the on-call lead to page, and which runbook "
            "applies?")

rag = MiniLiteRAG()
anchors, _, q = rag.anchors(QUESTION)
s, tau = rag.sem(q), rag.tau_dyn(anchors)
print(f"tau_dyn = {tau:.3f}\n")
for name in ("LEDGER DB", "PAYMENTS GATEWAY"):
    kept, pruned = rag.expand(name, s, tau)
    print(f"from anchor {name}:")
    for h in sorted(kept.values(), key=lambda h: -h.relevance)[1:]:
        print(f"  keep   hop {h.depth}  R={h.relevance:.3f}  {h.title}")
    for u, v, k, r in sorted(pruned, key=lambda p: -p[3])[:4]:
        print(f"  prune  hop {k}  R={r:.3f}  {v}")
    print(f"  ... {len(kept) - 1} kept, {len(pruned)} pruned\n")
