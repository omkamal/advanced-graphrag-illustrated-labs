"""(a) What LiteRAG starts from: a Microsoft GraphRAG index.

Loads the parquet artifacts written by `graphrag index` into NetworkX,
prints the shape of the graph, and exports a small JSON + NPZ copy that
the from-scratch scripts (03-08) use, so they need no GraphRAG install.
"""
import json

import lancedb
import networkx as nx
import numpy as np
import pandas as pd

IDX = "data/saffron_index"
ents = pd.read_parquet(f"{IDX}/entities.parquet")
rels = pd.read_parquet(f"{IDX}/relationships.parquet")
coms = pd.read_parquet(f"{IDX}/communities.parquet")
reps = pd.read_parquet(f"{IDX}/community_reports.parquet")
units = pd.read_parquet(f"{IDX}/text_units.parquet")

G = nx.Graph()
for e in ents.itertuples():
    G.add_node(e.title, description=e.description, type=e.type)
for r in rels.itertuples():      # duplicate pairs become one edge
    G.add_edge(r.source, r.target, description=r.description,
               weight=float(r.weight))

# One community per entity: level 0, the top of the Leiden hierarchy.
top = coms[coms.level == 0]
id2title = dict(zip(ents.id, ents.title))
for c in top.itertuples():
    for eid in c.entity_ids:
        G.nodes[id2title[eid]]["community"] = int(c.community)
for n in G:
    G.nodes[n].setdefault("community", -1)   # entity left unclustered

print(f"text units: {len(units)}   entities: {G.number_of_nodes()}   "
      f"edges: {G.number_of_edges()}   communities (level 0): {len(top)}")
print("\nhighest-degree entities:")
for n, d in sorted(G.degree, key=lambda x: -x[1])[:5]:
    print(f"  {d:3d}  {n:26s} community {G.nodes[n]['community']}")
print("\ncommunities (level 0):")
rep_title = dict(zip(reps.community, reps.title))
for c in top.itertuples():
    print(f"  C{c.community}  size {c.size:2d}  {rep_title[c.community]}")
print("\none edge, as stored:")
u, v = "PAYMENTS GATEWAY", "LEDGER DB"
print(f"  {u} -- {v}  weight={G[u][v]['weight']:.0f}")
print(f"  \"{G[u][v]['description']}\"")


def table(name):                     # vectors GraphRAG already paid for
    df = lancedb.connect(f"{IDX}/lancedb").open_table(name).to_pandas()
    return dict(zip(df.id, df.vector))


ev, cv, tv = (table(f"default-{t}") for t in
              ("entity-description", "community-full_content",
               "text_unit-text"))
graph = {
    "entities": [{"title": n, **G.nodes[n], "degree": G.degree[n]}
                 for n in G],
    "edges": [{"source": u, "target": v, **d}
              for u, v, d in G.edges(data=True)],
    "communities": [{"id": int(c.community), "title": rep_title[c.community]}
                    for c in top.itertuples()],
    "chunks": [{"id": u.id, "text": u.text} for u in units.itertuples()],
}
json.dump(graph, open("data/saffron_graph.json", "w"), indent=1)
rep_id = dict(zip(reps.community, reps.id))
np.savez_compressed(
    "data/saffron_vectors.npz",
    entity=np.array([ev[i] for i in ents.id], dtype=np.float32),
    entity_titles=np.array(list(ents.title)),
    community=np.array([cv[rep_id[c]] for c in top.community],
                       dtype=np.float32),
    community_ids=np.array(list(top.community)),
    chunk=np.array([tv[i] for i in units.id], dtype=np.float32),
)
print("\nexported data/saffron_graph.json and data/saffron_vectors.npz")
