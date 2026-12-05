"""Part (b), step 2: replay hypergraph retrieval by hand.

We open the bipartite graph that HyperGraphRAG wrote in step 1 and run the
retrieval the paper describes, one visible step at a time:
  lane 1  entity retrieval      similarity x entity score
  lane 2  hyperedge retrieval   similarity x hyperedge score
  expand  entities -> their hyperedges, hyperedges -> their entities
  fuse    the union of both harvests
Only embeddings are computed here (plus one tiny LLM call to pull the
entity names out of the question).
"""
import networkx as nx

from common import METER, WORK, Tee, chat, embed

say = Tee("04_two_lane_retrieval.txt")
QUESTION = ("Which patent did Northwind Robotics, Cedar Optics and Aalto "
            "Motors file together, all three at once, and in what year?")
K = 3                                   # keep the top 3 in each lane

G = nx.read_graphml(
    WORK / "lean" / "graph_chunk_entity_relation.graphml")
hyper = [n for n, d in G.nodes(data=True)
         if d["role"] == "hyperedge"]
ents = [n for n, d in G.nodes(data=True)
        if d["role"] == "entity"]


def clean(node):
    return node.replace("<hyperedge>", "").strip('"')


METER.label = "replay"
# two vector indexes over one graph: hyperedges and entities
H_vec = embed([clean(h) for h in hyper])
E_vec = embed([clean(e) + ": " + clean(G.nodes[e]["description"])
               for e in ents])
# extractor scores: 0-10 on hyperedges, 0-100 on memberships
h_score = [min(G.nodes[h]["weight"], 10) / 10 for h in hyper]
e_score = [max(G[e][h]["weight"] for h in G[e]) / 100
           for e in ents]

# --- lane 1: entity retrieval ---
names = chat("List the named entities in this question, "
             "separated by commas, nothing else.\n\n" + QUESTION)
q_ent = embed([names])[0]
lane1 = sorted(((float(E_vec[i] @ q_ent), e_score[i], ents[i])
                for i in range(len(ents))),
               key=lambda r: -r[0] * r[1])[:K]
say("question:", QUESTION)
say("entities found in the question:", names)
say("")
say("LANE 1  entity retrieval (similarity x score = rank score)")
for sim, score, e in lane1:
    say(f"  {sim:.3f} x {score:.2f} = {sim * score:.3f}  {clean(e)}")

# --- lane 2: hyperedge retrieval ---
q_vec = embed([QUESTION])[0]
lane2 = sorted(((float(H_vec[i] @ q_vec), h_score[i], hyper[i])
                for i in range(len(hyper))),
               key=lambda r: -r[0] * r[1])[:K]
say("")
say("LANE 2  hyperedge retrieval (similarity x score = rank score)")
for sim, score, h in lane2:
    say(f"  {sim:.3f} x {score:.2f} = {sim * score:.3f}  {clean(h)}")

# --- expansion in both directions ---
# entity -> its facts; the retrieved facts; then the union
from_entities = {h for _, _, e in lane1 for h in G[e]}
from_hyperedges = {h for _, _, h in lane2}
facts = from_entities | from_hyperedges
say("")
say(f"EXPAND  {len(lane1)} entities -> {len(from_entities)} hyperedges;  "
    f"{len(lane2)} hyperedges kept;  union = {len(facts)} n-ary facts")
for h in sorted(facts, key=lambda h: -G.degree(h)):
    tag = ("both" if h in from_entities and h in from_hyperedges
           else "entity lane" if h in from_entities else "hyperedge lane")
    say(f"  [{tag}] arity {G.degree(h)}: {clean(h)}")
    say(f"      members: {' | '.join(sorted(clean(m) for m in G[h]))}")

t = METER.total("replay")
say("")
say(f"tokens used: {t['prompt'] + t['completion']} "
    f"({t['calls']} API calls, no generation step)")
