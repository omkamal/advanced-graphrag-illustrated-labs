"""Look inside the index that hippo_lab.py built: nodes, synonymy edges,
and what the recognition-memory filter kept. Run after hippo_lab.py."""
import glob
import sqlite3
import igraph as ig

g = ig.Graph.Read_Pickle(glob.glob("work/hippo_demo/*/graph.pickle")[0])
print("nodes:")
for v in g.vs:
    kind = "passage" if v["name"].startswith("chunk") else "phrase "
    print(f"  {v.index} {kind} {v['content'][:60]}")
print("synonymy edges (weight = cosine similarity):")
seen = set()
for e in g.es:
    pair = tuple(sorted((e.source, e.target)))
    if 0 < e["weight"] < 1 and pair not in seen:
        seen.add(pair)
        a, b = (g.vs[i]["content"] for i in pair)
        print(f"  {a} <-> {b}  {e['weight']:.2f}")
con = sqlite3.connect("work/hippo_demo/llm_cache/gpt-4o-mini_cache.sqlite")
for message, meta in con.execute("select message, metadata from cache"):
    if "fact_after_filter" in message:
        print("recognition-memory filter reply:")
        print(" ", message.split("\n")[1])
        print("  usage:", meta)
