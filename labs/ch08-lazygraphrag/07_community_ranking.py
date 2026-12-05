"""Step 7 - show the ranking that decides where the search looks first.

No chat-model call. For the refined query of the traced run, rank all
chunks by embedding similarity, then score each top-level community by the
mean rank of its five best chunks (a lower score is more promising). Five
is the library's default for SearchConfig.community_ranking_chunks.

Run:  python 07_community_ranking.py
"""

import asyncio
from collections import defaultdict

import itk_query as qtd

from lazy_itk import build_index, models

K = 5
REFINED = (
    "What factors are contributing to longer commutes in Port Alder this "
    "autumn, such as repair work or driver shortages, and what measures "
    "is the city implementing to address these issues?"
)


async def main() -> None:
    _, embedder = models()
    articles, corpus, graph, embeddings, _ = await build_index(embedder)
    label = {a["id"]: a["relevant"] for a in articles}

    vector = (await embedder.embed([REFINED]))[0]
    ranking = qtd.rank_chunks(vector, embeddings)   # chunk ids, best first
    rank = {chunk: place for place, chunk in enumerate(ranking)}

    chunks_of = defaultdict(set)    # top-level community -> its chunks
    for chunk, concepts in graph.chunk_concepts.items():
        for concept in concepts:
            community = graph.community_of(concept, 0)
            if community is not None:
                chunks_of[community].add(chunk)

    print("community chunks  five best chunks (rank)"
          "                  promise")
    rows = []
    for community, chunks in chunks_of.items():
        best = sorted(chunks, key=rank.get)[:K]
        promise = sum(rank[c] for c in best) / len(best)
        rows.append((promise, community, len(chunks), best))
    for promise, community, size, best in sorted(rows):
        shown = " ".join(f"{corpus[c].source}({rank[c]})" for c in best)
        print(f"{community:<9} {size:>6}  {shown:<40} {promise:>7.1f}")

    top16 = [corpus[c].source for c in ranking[:16]]
    print("16 best chunks by embedding alone:", " ".join(top16))
    print("relevant among them:", sum(label[s] for s in top16))
    where = {corpus[c].source: rank[c] for c in ranking}
    print(f"rank of E4, the schools article: {where['E4']}")
    last = max(where[s] for s in where if label[s])
    print(f"rank of the last relevant article: {last}")


if __name__ == "__main__":
    asyncio.run(main())
