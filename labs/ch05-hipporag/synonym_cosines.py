"""Chapter 5 lab: the synonymy threshold on real numbers.
Cosine similarity of a few entity-name pairs with the encoder the lab uses.
HippoRAG's default threshold for a synonymy edge is 0.8.
"""
import numpy as np
from openai import OpenAI

MODEL = "text-embedding-3-small"
TAU = 0.8
pairs = [
    ("Stanford University", "Stanford"),
    ("Thomas Sudhof", "Sudhof"),
    ("USA", "United States"),
    ("USA", "Canada"),
    ("Thomas Sudhof", "Stanford University"),
]
names = sorted({n for p in pairs for n in p})
reply = OpenAI().embeddings.create(model=MODEL, input=names)
vec = {n: np.array(d.embedding) for n, d in zip(names, reply.data)}

print(f"model: {MODEL}   threshold tau = {TAU}")
for a, b in pairs:
    cos = float(vec[a] @ vec[b]
                / (np.linalg.norm(vec[a]) * np.linalg.norm(vec[b])))
    verdict = "linked" if cos >= TAU else "not linked"
    print(f"  {cos:.2f}  {verdict:10s}  {a} | {b}")
print("embedding tokens:", reply.usage.total_tokens)
