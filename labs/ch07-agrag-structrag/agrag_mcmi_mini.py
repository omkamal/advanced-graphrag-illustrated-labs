"""Chapter 7 lab, part 1: AGRAG's MCMI subgraph in miniature.

A ten-fact toy graph, real embeddings (text-embedding-3-small), one
gpt-4o-mini call to filter the mapped facts, NetworkX for the Steiner tree
and Personalized PageRank. Written for the book from the paper's
Definition 1 and Algorithm 3; it is not the official code.
Needs OPENAI_API_KEY in the environment.
"""
import numpy as np
import networkx as nx
from networkx.algorithms.approximation import steiner_tree
from openai import OpenAI

query = ("How exposed is Acme Motors to the bankruptcy of "
         "Borealis Metals?")
facts = [tuple(p.strip() for p in line.split("|"))
         for line in open("data/supplier_facts.txt") if line.strip()]

def embed(texts):
    out = OpenAI().embeddings.create(model="text-embedding-3-small",
                                     input=texts)
    vecs = np.array([d.embedding for d in out.data])
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True), out.usage

# edge cost: c_e = (1 - sim(query, fact)) / 2
vecs, usage = embed([query] + [" ".join(f) for f in facts])
sims = vecs[1:] @ vecs[0]
G = nx.Graph()
for (h, r, t), sim in zip(facts, sims):
    G.add_edge(h, t, relation=r, sim=float(sim), cost=float((1 - sim) / 2))

# step 1: map the query to its top-5 facts; an LLM filters them
top = [int(i) for i in np.argsort(-sims)[:5]]
listing = "\n".join(f"{i}: {' '.join(facts[i])}" for i in top)
reply = OpenAI().chat.completions.create(
    model="gpt-4o-mini", temperature=0,
    messages=[{"role": "user", "content":
               f"Question: {query}\nFacts:\n{listing}\n"
               "Reply with the numbers of the facts needed to answer "
               "the question, comma-separated, nothing else."}])
kept = [int(x) for x in reply.choices[0].message.content.split(",")]
terminals = sorted({n for i in kept for n in (facts[i][0], facts[i][2])})

# node influence: Personalized PageRank seeded at the terminals
# The paper sets p[u] = 1 for every terminal (it does not normalise p),
# so scores sum to the number of terminals; NetworkX normalises, hence
# the multiplication.
pr = nx.pagerank(G, alpha=0.5, personalization={n: 1 for n in terminals},
                 weight=None)
s = {n: len(terminals) * v for n, v in pr.items()}

def ratio(H):                      # total cost-score ratio of a subgraph
    return sum(d["cost"] / (s[u] + s[v]) for u, v, d in H.edges(data=True))

# step 3: minimum-cost Steiner tree over the terminals (Mehlhorn)
tree = steiner_tree(G, terminals, weight="cost", method="mehlhorn")
H = nx.Graph(tree)

# step 4: greedy expansion while a neighbour beats the current ratio
log = []
while True:
    best = None
    for u, v, d in G.edges(data=True):
        if H.has_edge(u, v) or not (u in H or v in H):
            continue
        outside = [n for n in (u, v) if n not in H]
        if outside:                        # edge to a new node v: c_e / s_v
            bargain = d["cost"] / s[outside[0]]
        else:                              # edge closing a cycle: score it
            bargain = d["cost"] / (s[u] + s[v])   # as Eq. 15 would count it
        if best is None or bargain < best[0]:
            best = (bargain, u, v, d)
    if best is None or best[0] >= ratio(H):
        log.append(("stop", best, ratio(H)))
        break
    log.append(("add", best, ratio(H)))
    H.add_edge(best[1], best[2], **best[3])

def show(H):
    for u, v, d in H.edges(data=True):
        print(f"  ({u}, {d['relation']}, {v})")

if __name__ == "__main__":
    print("query:", query)
    print("tokens: embeddings", usage.total_tokens, " filter call",
          reply.usage.prompt_tokens, "+", reply.usage.completion_tokens)
    print("facts, most similar first (sim, cost):")
    for (h, r, t), sim in sorted(zip(facts, sims), key=lambda x: -x[1]):
        print(f"  {sim:.2f} {(1 - sim) / 2:.2f}  {h} | {r} | {t}")
    print("mapped facts", top, "-> kept by the LLM filter", kept)
    print("terminals:", ", ".join(terminals))
    print("influence s:")
    for n, v in sorted(s.items(), key=lambda x: -x[1]):
        print(f"  {v:.3f}  {n}")
    print(f"Steiner tree, r(G) = {ratio(tree):.2f}:")
    show(tree)
    for kind, best, r_now in log:
        if best:
            b, u, v, d = best
            sign = "<" if kind == "add" else ">="
            print(f"{kind}: ({u}, {d['relation']}, {v})")
            print(f"      ratio {b:.2f} {sign} r(G) = {r_now:.2f}")
    print("final subgraph:", H.number_of_nodes(), "nodes,",
          H.number_of_edges(), "edges, r(G) =", round(ratio(H), 2))
    show(H)
    print("cycles:", nx.cycle_basis(H))
