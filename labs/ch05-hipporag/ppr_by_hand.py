"""Personalized PageRank on the chapter's four-node toy graph, by hand.

No LLM, no HippoRAG: only NumPy. It reproduces the worked example in
Chapter 5 (Equations 5.3 to 5.8) so every number in the text can be checked.
"""
import numpy as np

nodes = ["Stanford", "Sudhof", "Alzheimer's", "California"]
edges = [("Stanford", "Sudhof"),        # from passage P1
         ("Sudhof", "Alzheimer's"),     # from passage P2
         ("Stanford", "California")]    # from passage P3
passages = {"P1": ["Sudhof", "Stanford"],
            "P2": ["Sudhof", "Alzheimer's"],
            "P3": ["Stanford", "California"]}
idx = {n: i for i, n in enumerate(nodes)}

# adjacency matrix, then normalise each COLUMN to sum to one -> M
A = np.zeros((4, 4))
for u, v in edges:
    A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1
M = A / A.sum(axis=0)

# node specificity s_i = 1 / (number of passages that mention node i)
n_pass = {n: sum(n in ents for ents in passages.values()) for n in nodes}
seeds = ["Stanford", "Alzheimer's"]
p = np.zeros(4)
for s in seeds:
    p[idx[s]] = 1 / n_pass[s]
p = p / p.sum()

d = 0.5                                  # HippoRAG's damping factor
r = (1 - d) * np.linalg.solve(np.eye(4) - d * M, p)   # Equation 5.6

np.set_printoptions(precision=3, suppress=True)
print("M (columns sum to 1):"); print(M)
print("passages per node:", n_pass)
print("p =", dict(zip(nodes, p.round(3))))
print("r* =", dict(zip(nodes, r.round(3))), " sum =", r.sum().round(3))

# the same answer, built hop by hop (Equation 5.7, the Neumann series)
term, total = (1 - d) * p, np.zeros(4)
for k in range(6):
    total += term
    print(f"hop {k}: adds {term.round(3)}  running total {total.round(3)}")
    term = d * M @ term

# Equation 5.8: a passage's score is the sum of its entities' scores
for name, ents in passages.items():
    print(name, round(sum(r[idx[e]] for e in ents), 3), ents)
