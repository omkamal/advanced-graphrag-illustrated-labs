"""Checks the hand-worked numbers printed in Chapter 1."""
import numpy as np


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


q = np.array([1.0, 1.0])
for name, v in [("A", np.array([2.0, 2.0])),
                ("B", np.array([1.0, 0.0])),
                ("C", np.array([-1.0, 1.0]))]:
    print(f"cos(q, {name}) = {cosine(q, v):.2f}")

for hops in (3, 5):
    print(f"0.8 ** {hops} = {0.8 ** hops:.2f}")
