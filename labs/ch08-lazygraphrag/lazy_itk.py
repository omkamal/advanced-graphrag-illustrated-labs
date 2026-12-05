"""LazyGraphRAG-style search with Microsoft's itk-query package.

Two functions, the two halves of the chapter: build_index() never calls a
chat model, lazy_answer() spends a fixed budget of relevance tests.
"""

from __future__ import annotations

import shutil
import time

from common import CACHE, CHAT_MODEL, EMBED_MODEL, load_articles

import itk_query as qtd
from itk_core.openai_configuration import OpenAIConfiguration
from itk_core.openai_embedder import OpenAIEmbedder


def models() -> tuple[qtd.OpenAILLM, qtd.ItkEmbedder]:
    """Chat model and embedder; both read OPENAI_API_KEY from the env."""
    cfg = OpenAIConfiguration(
        {"model": CHAT_MODEL, "embedding_model": EMBED_MODEL}
    )
    llm = qtd.OpenAILLM(cfg)
    embedder = qtd.ItkEmbedder(OpenAIEmbedder(cfg, db_path=str(CACHE)))
    return llm, embedder


async def build_index(embedder, *, fresh: bool = False):
    """Chunks, concept graph, chunk embeddings. No chat-model call."""
    if fresh and CACHE.exists():
        shutil.rmtree(CACHE)  # forget cached embeddings: a cold run
    articles = load_articles()
    timings = {}

    start = time.perf_counter()
    docs = [
        qtd.Document(source=a["id"], text=a["title"] + ". " + a["text"])
        for a in articles
    ]
    corpus = qtd.chunk_documents(docs, chunk_size=500)
    timings["chunk"] = time.perf_counter() - start

    start = time.perf_counter()
    # The library default, max_cluster_size=25, suits real corpora.
    # Ours is tiny, so we ask for small clusters to get two levels.
    graph = qtd.build_concept_graph(corpus, max_cluster_size=4)
    timings["graph"] = time.perf_counter() - start

    start = time.perf_counter()
    embeddings = await qtd.embed_chunks(corpus, embedder)
    timings["embed"] = time.perf_counter() - start
    return articles, corpus, graph, embeddings, timings


async def lazy_answer(question, budget, corpus, graph, embeddings, llm,
                      embedder, meter):
    """Refine the query, search within the budget, map and reduce."""
    meter.stage = "refine"
    expanded = await qtd.rewrite_query(question, graph, llm)

    meter.stage = "search"
    config = qtd.SearchConfig(
        relevance_test_budget=budget,   # the one dial
        community_relevance_tests=2,    # tests per community visit
        relevance_test_batch_size=2,    # tests sent in one batch
        irrelevant_community_restart=3,
        adjacent_test_steps=0,          # do not test neighbour chunks
        analysis_update_interval=0,     # no live theme analysis
    )
    result = await qtd.search(
        question, corpus, graph, embeddings,
        llm=llm, embedder=embedder,
        expanded_query=expanded, config=config,
    )

    meter.stage = "answer"
    answer = await qtd.build_answer(result, corpus, llm)
    return expanded, result, answer
