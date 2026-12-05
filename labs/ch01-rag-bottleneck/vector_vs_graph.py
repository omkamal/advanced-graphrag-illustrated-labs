"""Chapter 1 lab: the RAG bottleneck on a toy corpus.

Part 1 runs plain vector retrieval on nine one-sentence chunks.
Part 2 answers the same question by walking a tiny hand-built graph.
"""
import networkx as nx
import numpy as np
from openai import OpenAI

client = OpenAI()                     # reads OPENAI_API_KEY from the env


def embed(text):
    reply = client.embeddings.create(
        model="text-embedding-3-small", input=text)
    return np.array(reply.data[0].embedding)


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


chunks = [
    "The Mac product line is our biggest revenue line this year.",
    "Mira Tanaka, the chief financial officer, owns the Mac revenue line.",
    "Mac revenue is highly sensitive to component supply.",
    "A factory fire in Malaysia cut component supply for a quarter.",
    "The executive team reviewed market conditions and revenue trends.",
    "Market conditions affect every executive's bonus, tied to revenue.",
    "Our biggest customer renewed its contract for three more years.",
    "Marketing owns the brand guidelines and the events calendar.",
    "The office coffee machine was replaced in March.",
]
question = ("Which market condition affects the executive "
            "who owns our biggest revenue line?")
k = 3

# ---- Part 1: vector retrieval ---------------------------------------------
q = embed(question)
scores = [cosine(q, embed(c)) for c in chunks]
top_k = sorted(zip(scores, chunks), reverse=True)[:k]
# only proximity is used -- relationships are invisible

print("Vector retrieval, top", k)
for score, chunk in top_k:
    print(f"  {score:.3f}  {chunk}")
print("All nine chunks, ranked")
for score, chunk in sorted(zip(scores, chunks), reverse=True):
    print(f"  {score:.3f}  {chunk}")

# ---- Part 2: graph traversal ----------------------------------------------
G = nx.DiGraph()
G.add_node("CFO", kind="Executive")
G.add_node("Mac revenue", kind="FinancialMetric")
G.add_node("component supply", kind="MarketCondition")
G.add_edge("CFO", "Mac revenue", type="owns")
G.add_edge("Mac revenue", "component supply", type="affected_by")

print("Graph traversal from CFO, up to 3 hops")
paths = nx.single_source_shortest_path(G, "CFO", cutoff=3)
for node, path in paths.items():
    if G.nodes[node]["kind"] == "MarketCondition":
        steps = [path[0]]
        for u, v in zip(path, path[1:]):
            steps.append(f"-[{G.edges[u, v]['type']}]-> {v}")
        print("  " + " ".join(steps))
