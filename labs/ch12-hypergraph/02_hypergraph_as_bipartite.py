"""Part (a), step 2: a hypergraph stored as a bipartite graph.

Entity nodes on one side, hyperedge nodes on the other, one ordinary edge
for every "this entity takes part in this fact". Plain NetworkX; no LLM,
no API key. A short cross-check with the XGI hypergraph library at the end.
"""
import networkx as nx
import xgi

from common import Tee

say = Tee("02_hypergraph_as_bipartite.txt")
N, C, A = "Northwind Robotics", "Cedar Optics", "Aalto Motors"
TL = "Tri-Lens patent"

# hyperedge id -> (the fact in plain words, the entities it joins)
FACTS = {
    "h1": ("In 2019 Northwind Robotics, Cedar Optics and Aalto "
           "Motors jointly filed the Tri-Lens patent.",
           [N, C, A, TL, "2019"]),
    "h2": ("In 2021 Northwind Robotics and Cedar Optics filed the lens "
           "calibration patent.", [N, C, "Lens calibration patent", "2021"]),
    "h3": ("In 2022 Cedar Optics and Aalto Motors filed the heated housing "
           "patent.", [C, A, "Heated housing patent", "2022"]),
    "h4": ("In 2023 Aalto Motors and Northwind Robotics filed the roof "
           "bracket patent.", [A, N, "Roof bracket patent", "2023"]),
    "h5": ("In 2020 Northwind Robotics licensed the Tri-Lens "
           "patent to Helix Drones for Japan at a 4 percent "
           "royalty.",
           [N, TL, "Helix Drones", "Japan", "4 percent", "2020"]),
    "h6": ("In 2021 Northwind Robotics licensed the Tri-Lens "
           "patent to Kestrel Aero for Canada at a 6 percent "
           "royalty.",
           [N, TL, "Kestrel Aero", "Canada", "6 percent", "2021"]),
}

# --- build: hyperedge -> node; membership -> edge ---
B = nx.Graph()
for hid, (text, members) in FACTS.items():
    B.add_node(hid, role="hyperedge", text=text)
    for entity in members:
        B.add_node(entity, role="entity")
        B.add_edge(hid, entity)

n_h = sum(d["role"] == "hyperedge" for _, d in B.nodes(data=True))
say(f"bipartite store: {n_h} hyperedge nodes, "
    f"{B.number_of_nodes() - n_h} entity nodes, "
    f"{B.number_of_edges()} membership edges")


# --- three retrievals, each a neighbourhood lookup ---
def facts_of(entity):           # entity -> the facts it is in
    return sorted(B[entity])


def members_of(hid):            # fact -> everything it joins
    return sorted(B[hid])


def facts_with_all(*entities):  # facts that join ALL of these
    sets = (set(B[e]) for e in entities)
    return sorted(set.intersection(*sets))


say("")
say("by entity    Cedar Optics ->", facts_of(C))
say("by hyperedge h5 ->", members_of("h5"))
say("all three filers together ->", facts_with_all(N, C, A))
for hid in facts_with_all(N, C, A):
    say("   ", B.nodes[hid]["text"])
say("Helix Drones + royalty ->",
    [m for h in facts_of("Helix Drones") for m in members_of(h)
     if "percent" in m])

# --- lossless: rebuild the hypergraph from the store ---
rebuilt = {h: set(B[h]) for h, d in B.nodes(data=True)
           if d["role"] == "hyperedge"}
original = {h: set(members) for h, (_, members) in FACTS.items()}
say("")
say("round trip hypergraph -> bipartite -> hypergraph identical?",
    rebuilt == original)

# --- cross-check with a hypergraph library ---
H = xgi.Hypergraph({h: members for h, (_, members) in FACTS.items()})
say("")
say(f"XGI: {H.num_nodes} nodes, {H.num_edges} hyperedges, "
    f"largest arity {H.edges.size.max()}")
say("XGI memberships of Cedar Optics:", sorted(H.nodes.memberships(C)))
say("incidence matrix shape (entities x hyperedges):",
    xgi.incidence_matrix(H, sparse=False).shape)
pairwise = xgi.to_graph(H)            # the flattened, pairs-only view
say(f"flattened to pairs: {pairwise.number_of_edges()} edges, "
    f"against {B.number_of_edges()} membership edges in the bipartite store")
