"""(e) Phase 3 from scratch: consensus ranking (Eq. 8), then chains.

The explored subgraph becomes short relational statements, strongest
entities first, instead of a pile of chunks.
"""
import json
import textwrap

import tiktoken

from miniliterag import MiniLiteRAG

QUESTION = ("Checkout cannot take payments because Ledger DB writes are "
            "failing. Who is the on-call lead to page, and which runbook "
            "applies?")

rag = MiniLiteRAG()
enc = tiktoken.get_encoding("o200k_base")
count = lambda text: len(enc.encode(text))
out = rag.retrieve(QUESTION)

print(f"{'entity':26s} reached by  proximity  S_cons")
for title, cons, i_rate, prox in out["ranked"]:
    n = round(i_rate * len(out["anchors"]))
    print(f"{title:26s} {n}/{len(out['anchors'])} anchors  {prox:.3f}     "
          f"{cons:.3f}")

chains = rag.chains(out["ranked"])
print(f"\n{len(chains)} reasoning chains:")
for c in chains:
    a, rest = c.split(" --[", 1)
    desc, b = rest.rsplit("]--> ", 1)
    print(f"  {a} -> {b}")
    print(textwrap.fill(f'"{desc}"', 68, initial_indent="      ",
                        subsequent_indent="       "))

BROAD = "Which systems react after an order is placed?"
sizes = {}
for label, q in (("running question", QUESTION), ("broad question", BROAD)):
    res = rag.retrieve(q)
    sizes[label] = {
        "nodes kept": len(res["ranked"]),
        "five retrieved chunks": count("\n\n".join(
            rag.top_chunks(rag.embed(q), 5))),
        "raw subgraph lists": count(rag.retrieve(q, raw=True)["context"]),
        "chains + definitions": count(res["context"]),
        "chains only": count("\n".join(rag.chains(res["ranked"]))),
    }
print("\ncontext size in tokens      running question   broad question")
for k in sizes["running question"]:
    print(f"  {k:24s} {sizes['running question'][k]:12d} "
          f"{sizes['broad question'][k]:16d}")
json.dump(sizes, open("outputs/07_context_sizes.json", "w"), indent=1)
