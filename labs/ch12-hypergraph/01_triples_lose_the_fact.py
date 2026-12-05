"""Part (a), step 1: what pairs cannot hold.

Two small experiments, no LLM, no API key:
  A. flatten one three-party fact and three two-party facts into pairwise
     edges, and check whether the two results can be told apart;
  B. split two n-ary facts into subject-predicate-object triples, then try
     to put the facts back together from the triples alone.
"""
from itertools import combinations, product

from common import Tee

say = Tee("01_triples_lose_the_fact.txt")
N, C, A = "Northwind Robotics", "Cedar Optics", "Aalto Motors"


# --- A. clique expansion: each pair in a fact becomes an edge ---
def flatten(facts):
    return {frozenset(pair) for fact in facts
            for pair in combinations(sorted(fact), 2)}


world_1 = [{N, C, A}]               # ONE patent, three filers
world_2 = [{N, C}, {C, A}, {A, N}]  # THREE patents, two filers

say("A. Flattening facts into pairs")
for name, world in (("world 1", world_1), ("world 2", world_2)):
    say(f"  {name}: {len(world)} fact(s) -> pairwise edges:")
    for edge in sorted(sorted(e) for e in flatten(world)):
        say(f"      {edge[0]} -- {edge[1]}")
say("  same edges?", flatten(world_1) == flatten(world_2))
say("  same facts?", world_1 == world_2)

# --- B. split n-ary facts into triples, then reconstruct ---
licences = [
    {"licensee": "Helix Drones", "territory": "Japan",
     "royalty": "4 percent", "year": "2020"},
    {"licensee": "Kestrel Aero", "territory": "Canada",
     "royalty": "6 percent", "year": "2021"},
]
PATENT = "Tri-Lens patent"


def to_triples(fact):
    """The usual move: hang everything off one shared entity."""
    return [(PATENT, "licensed_to", fact["licensee"]),
            (PATENT, "licensed_in", fact["territory"]),
            (PATENT, "royalty", fact["royalty"]),
            (PATENT, "licensed_in_year", fact["year"])]


triples = [t for fact in licences for t in to_triples(fact)]
say("")
say(f"B. {len(licences)} licence facts -> {len(triples)} triples")
for t in triples:
    say("    ", t)


def objects(predicate):
    return [o for s, p, o in triples
            if s == PATENT and p == predicate]


# Every combination below is consistent with the triples.
candidates = list(product(
    objects("licensed_to"), objects("licensed_in"),
    objects("royalty"), objects("licensed_in_year")))
truth = {(f["licensee"], f["territory"], f["royalty"], f["year"])
         for f in licences}
say(f"  facts consistent with the triples: {len(candidates)}")
say(f"  of which true: {sum(c in truth for c in candidates)}"
    f"   ghosts: {sum(c not in truth for c in candidates)}")
ghost = ("Helix Drones", "Canada", "6 percent", "2020")
say("  one ghost:", ghost, "-> consistent?", ghost in candidates)
say("  'What royalty does Helix Drones pay?' ->",
    objects("royalty"))

# --- the same two facts kept whole: one hyperedge each ---
hyperedges = [(PATENT, N, f["licensee"], f["territory"], f["royalty"],
               f["year"]) for f in licences]
answer = [h[4] for h in hyperedges if "Helix Drones" in h]
say("")
say("C. The same facts as hyperedges")
for h in hyperedges:
    say(f"    arity {len(h)}:", h)
say("  'What royalty does Helix Drones pay?' ->", answer)
