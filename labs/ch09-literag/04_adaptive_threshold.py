"""(c) Query-adaptive thresholding (Eq. 3): the bar moves with the query.

tau_dyn = min(1, tau_base + lambda * max anchor score). A node v at hop k
is admitted when S_sem(q, v) * d**k * P_hub >= tau_dyn, so the similarity
a node needs at hop k is at least tau_dyn / d**k.
"""
import json

from miniliterag import DECAY, LAMBDA, TAU_BASE, MiniLiteRAG

QUERIES = [
    ("names two entities", "How long does a Ledger DB failover take under "
                           "runbook RB-114?"),
    ("names one entity", "Checkout cannot take payments because Ledger DB "
                         "writes are failing. Who is the on-call lead to "
                         "page, and which runbook applies?"),
    ("names a concept", "Which systems react after an order is placed?"),
    ("vague", "What keeps deliveries on time?"),
]
rag = MiniLiteRAG()
print(f"tau_dyn = min(1, {TAU_BASE} + {LAMBDA} * max S(a));  d = {DECAY}\n")
print(f"{'query':20s} max S(a)  tau_dyn  need@hop1  need@hop2  nodes kept")
rows = []
for label, q in QUERIES:
    out = rag.retrieve(q)
    best = max(a[4] for a in out["anchors"])
    tau = out["tau"]
    kept = len(out["ranked"])
    rows.append({"label": label, "max_anchor": best, "tau": tau,
                 "kept": kept, "anchors": len(out["anchors"])})
    print(f"{label:20s} {best:7.3f}  {tau:7.3f}  {tau / DECAY:9.3f}  "
          f"{tau / DECAY ** 2:9.3f}  {kept:6d}")
json.dump(rows, open("outputs/04_adaptive_threshold.json", "w"), indent=1)
print("\nA similarity above 1.0 cannot exist: where need@hop2 > 1, the walk"
      "\nstops after one hop no matter what k_max says.")
