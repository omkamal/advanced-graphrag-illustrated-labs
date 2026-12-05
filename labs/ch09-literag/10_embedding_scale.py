"""Why LiteRAG's thresholds do not transfer between embedding models.

Compares the cosine scale of three indexes without calling any API:
the DistComp D40 vectors shipped with the official repo
(gemini-embedding-001), our Saffron index (text-embedding-3-small), and
the same D40 corpus re-embedded with text-embedding-3-small by script 09.
For each, every text chunk is compared with every entity description.
"""
import json

import lancedb
import numpy as np


def scale(uri):
    db = lancedb.connect(uri)
    load = lambda t: np.array(
        db.open_table(t).to_pandas()["vector"].tolist(), dtype=np.float32)
    ent, chunk = load("default-entity-description"), load(
        "default-text_unit-text")
    ent /= np.linalg.norm(ent, axis=1, keepdims=True)
    chunk /= np.linalg.norm(chunk, axis=1, keepdims=True)
    return chunk @ ent.T                       # all chunk-entity cosines


INDEXES = {
    "gemini-embedding-001 (DistComp D40, shipped)":
        "_upstream/LiteRAG/example-data/doc40/output/lancedb",
    "text-embedding-3-small (Saffron)": "data/saffron_index/lancedb",
    "text-embedding-3-small (DistComp D40, script 09)":
        "work/doc40/lancedb",
}
print(f"{'embedding model (index)':49s} median  p95    best")
out = {}
for name, uri in INDEXES.items():
    s = scale(uri)
    med, p95 = np.median(s), np.percentile(s, 95)
    best = np.median(s.max(axis=1))            # typical best-matching entity
    out[name] = {"median": float(med), "p95": float(p95),
                 "best": float(best),
                 "hist": np.histogram(s, bins=40, range=(0, 1))[0].tolist()}
    print(f"{name:49s} {med:.3f}  {p95:.3f}  {best:.3f}")
json.dump(out, open("outputs/10_embedding_scale.json", "w"))
a, b = list(out.values())[:2]
slope = (a["best"] - a["median"]) / (b["best"] - b["median"])
print(f"\nquantile-matching map used by miniliterag.calibrate():\n"
      f"  s = {a['median']:.3f} + {slope:.3f} * (cos - {b['median']:.3f})")
