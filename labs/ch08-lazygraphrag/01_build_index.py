"""Step 1 - build the lazy index and show that no chat model was called.

Run:  python 01_build_index.py            (prints the index statistics)
"""

import asyncio
from itertools import combinations

import networkx as nx
import numpy as np
from itk_core.usage import usage_callback

from common import Meter, show
from lazy_itk import build_index, models


def raw_cooccurrence(graph) -> nx.Graph:
    """The co-occurrence graph before the library prunes it (for printing)."""
    raw = nx.Graph()
    for concepts in graph.chunk_concepts.values():
        raw.add_nodes_from(concepts)
        for a, b in combinations(concepts, 2):
            weight = raw.get_edge_data(a, b, {}).get("weight", 0)
            raw.add_edge(a, b, weight=weight + 1)
    return raw


async def main() -> None:
    meter = Meter()
    meter.stage = "index"
    _, embedder = models()
    with usage_callback(meter):
        articles, corpus, graph, embeddings, secs = await build_index(
            embedder, fresh=True
        )

    words = sum(len(a["text"].split()) for a in articles)
    print(f"articles: {len(articles)}   words: {words}   "
          f"chunks: {len(corpus)}")

    raw = raw_cooccurrence(graph)
    degrees = np.array([d for _, d in raw.degree()])
    cutoff = degrees.mean() + 3 * degrees.std()
    hubs = sorted(
        ((d, n) for n, d in raw.degree() if d > cutoff), reverse=True
    )
    print(f"noun-phrase concepts found: {raw.number_of_nodes()}")
    print(f"co-occurrence edges found:  {raw.number_of_edges()}")
    print(f"hub cutoff (mean + 3 std of degree): {cutoff:.1f}")
    show("hubs dropped: " + ", ".join(f"{n} ({d})" for d, n in hubs),
         width=72)

    kept = graph.graph
    print(f"after pruning: {kept.number_of_nodes()} concepts, "
          f"{kept.number_of_edges()} edges")
    print(f"communities: {len(graph.communities)} "
          f"on {graph.max_level + 1} levels")
    for community in graph.communities:
        indent = 2 + 2 * community.level
        concepts = ", ".join(community.concepts)
        show(" " * indent + f"{community.id}: {concepts}", indent + 5, 72)

    print(f"seconds: chunk {secs['chunk']:.2f}  graph {secs['graph']:.2f}  "
          f"embed {secs['embed']:.2f}")
    chat_in, chat_out = meter.chat_tokens()
    print(f"chat-model tokens at index time: {chat_in + chat_out}")
    for key, calls, t_in, _ in meter.rows():
        print(f"{key}: {calls} calls, {t_in} tokens")
    print(f"index cost: ${meter.dollars:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
