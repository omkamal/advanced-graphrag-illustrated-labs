"""(b) Phase 1 from scratch: query-conditioned anchor selection (Eq. 1-2).

No LLM is called. One embedding of the question is the only API call.
"""
from miniliterag import (ALPHA, BETA_EXACT, BETA_FUZZY, GAMMA, TAU_ANCHOR,
                         MiniLiteRAG)

QUESTION = ("Checkout cannot take payments because Ledger DB writes are "
            "failing. Who is the on-call lead to page, and which runbook "
            "applies?")

rag = MiniLiteRAG()
anchors, pool, _ = rag.anchors(QUESTION)
beta = BETA_EXACT + BETA_FUZZY
print(f"S(v) = {ALPHA}*S_sem + {beta:.2f}*S_lex + {GAMMA}*S_com,"
      f"  anchor if S(v) >= {TAU_ANCHOR}\n")
print(f"{'candidate (top-8 by vector)':28s} S_sem  S_lex  S_com    S(v)")
for title, sem, lex, com, score in sorted(pool, key=lambda r: -r[4]):
    flag = "anchor" if score >= TAU_ANCHOR else "-"
    print(f"{title:28s} {sem:.3f}  {lex:.3f}  {com:.3f}   {score:.3f}  {flag}")
print(f"\n{len(anchors)} anchors; strongest = "
      f"{max(anchors, key=lambda r: r[4])[0]}")
