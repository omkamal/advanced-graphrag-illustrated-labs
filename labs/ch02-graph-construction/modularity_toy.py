"""Checks the hand-worked modularity example printed in Chapter 2.

Two triangles joined by one bridge edge: six nodes, seven edges.
"""
import networkx as nx
from networkx.algorithms.community import modularity

G = nx.Graph([(1, 2), (2, 3), (1, 3),      # triangle one
              (4, 5), (5, 6), (4, 6),      # triangle two
              (3, 4)])                     # the bridge

print(f"two triangles: Q = {modularity(G, [{1, 2, 3}, {4, 5, 6}]):.3f}")
print(f"one big blob:  Q = {modularity(G, [{1, 2, 3, 4, 5, 6}]):.3f}")
print(f"error pipeline: 0.9 ** 3 = {0.9 ** 3:.3f}")
