"""LazyGraphRAG from scratch: a teaching version, not the product.

It follows the six rows of Table 1 in the Microsoft Research blog post
(build index, summarize index = nothing, refine query, match query, map
answers, reduce answers) with spaCy, NetworkX and plain OpenAI calls.
Written for this book; it shares no code with any Microsoft repository.

Run:  python lazy_mini.py 24        (24 = the relevance-test budget)
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import numpy as np
import spacy
from openai import OpenAI

from common import (CHAT_MODEL, EMBED_MODEL, PRICE, QUESTION, load_articles,
                    show)

client = OpenAI()  # reads OPENAI_API_KEY from the environment
nlp = spacy.load("en_core_web_sm")
USAGE: Counter = Counter()  # tokens per stage, filled by chat() and embed()
STAGE = "index"


def chat(prompt: str, *, as_json: bool = False, max_tokens: int = 900) -> str:
    reply = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"} if as_json else None,
    )
    USAGE[STAGE, "chat_in"] += reply.usage.prompt_tokens
    USAGE[STAGE, "chat_out"] += reply.usage.completion_tokens
    USAGE[STAGE, "calls"] += 1
    return reply.choices[0].message.content


def embed(texts: list[str]) -> np.ndarray:
    reply = client.embeddings.create(model=EMBED_MODEL, input=texts)
    USAGE[STAGE, "embed"] += reply.usage.total_tokens
    vectors = np.array([item.embedding for item in reply.data])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# ---------------------------------------------------------------- index --

@dataclass
class Index:
    chunks: list[str]
    vectors: np.ndarray           # one unit vector per chunk
    graph: nx.Graph               # concept co-occurrence graph, pruned
    members: dict[str, list[int]]  # community id -> chunk numbers
    children: dict[str, list[str]]  # community id -> sub-community ids
    top: list[str]                # ids of the top-level communities


def noun_phrases(text: str) -> list[str]:
    """Multi-word noun phrases, lower-cased, without 'the', 'a', numbers."""
    found = set()
    for phrase in nlp(text).noun_chunks:
        words = [
            token.lemma_.lower() for token in phrase
            if token.is_alpha and not token.is_stop
        ]
        if len(words) >= 2:
            found.add(" ".join(words))
    return sorted(found)


def split(graph: nx.Graph, nodes) -> list[set[str]]:
    """Communities of one (sub)graph: groups of tightly linked concepts."""
    sub = graph.subgraph(nodes)
    if sub.number_of_edges() == 0:
        return [set(nodes)]
    return nx.community.louvain_communities(sub, weight="weight", seed=42)


def build_index(chunks: list[str]) -> Index:
    """No language model here: noun phrases, counting, and clustering."""
    concepts = [noun_phrases(chunk) for chunk in chunks]

    graph = nx.Graph()
    for found in concepts:
        for a, b in combinations(found, 2):   # same chunk = co-occurrence
            weight = graph.get_edge_data(a, b, {"weight": 0})["weight"]
            graph.add_edge(a, b, weight=weight + 1)

    # Graph statistics instead of judgement: drop hubs that touch
    # everything, pairs seen together only once, and what is left alone.
    degree = np.array([d for _, d in graph.degree()])
    cutoff = degree.mean() + 3 * degree.std()
    graph.remove_nodes_from([n for n, d in graph.degree() if d > cutoff])
    graph.remove_edges_from(
        [(a, b) for a, b, w in graph.edges(data="weight") if w < 2]
    )
    graph.remove_nodes_from(list(nx.isolates(graph)))

    # Two levels of communities: topics, then sub-topics inside each topic.
    home: dict[str, list[str]] = {}       # concept -> its community ids
    children: dict[str, list[str]] = {}
    top = []
    for i, topic in enumerate(split(graph, graph.nodes), start=1):
        top.append(f"{i}")
        subtopics = split(graph, topic)
        if len(subtopics) > 1:
            children[f"{i}"] = [
                f"{i}.{j}" for j in range(1, len(subtopics) + 1)
            ]
        for j, subtopic in enumerate(subtopics, start=1):
            for concept in subtopic:
                home[concept] = [f"{i}", f"{i}.{j}"]

    # A chunk joins every community that one of its concepts lives in.
    members: dict[str, list[int]] = defaultdict(list)
    for number, found in enumerate(concepts):
        ids = {cid for concept in found for cid in home.get(concept, [])}
        for cid in ids or {"0"}:          # "0" = chunks with no concept
            members[cid].append(number)
    if "0" in members:
        top.append("0")

    return Index(chunks, embed(chunks), graph, dict(members), children, top)


# ---------------------------------------------------------------- query --

def refine(question: str, index: Index, n: int = 3) -> tuple[list[str], str]:
    """One model call: split the question, and anchor it in the corpus."""
    ranked = sorted(index.graph.degree, key=lambda item: -item[1])
    concepts = ", ".join(name for name, _ in ranked[:40])
    reply = json.loads(chat(
        f"Question: {question}\n"
        f"Concepts found in the documents: {concepts}\n"
        f"Return JSON with two keys. 'subqueries': {n} short questions "
        "that together cover the question. Keep each one as general as "
        "the question itself and assume no facts; you may borrow wording "
        "from the concepts. 'expanded': one sentence that restates the "
        "question and names what the subqueries ask about.",
        as_json=True,
    ))
    return reply["subqueries"][:n], reply["expanded"]


def is_relevant(query: str, chunk: str) -> bool:
    """The relevance test: one small call, one token of answer."""
    reply = chat(
        f"Text:\n{chunk}\n\nQuestion: {query}\n\n"
        "Could the text help to answer the question, directly or as "
        "useful background? Answer Yes or No.",
        max_tokens=1,
    )
    return reply.strip().lower().startswith("y")


def match(query: str, index: Index, budget: int, k: int = 2):
    """Best-first inside breadth-first, deepening within the budget."""
    similarity = index.vectors @ embed([query])[0]
    rank = {int(c): r for r, c in enumerate(np.argsort(-similarity))}
    tested: dict[int, bool] = {}
    log = []

    def untested(cid: str) -> list[int]:
        """Chunks of a community not yet tested, best match first."""
        return sorted(
            (c for c in index.members.get(cid, []) if c not in tested),
            key=rank.get,
        )

    def promise(cid: str) -> float:
        """Mean rank of the community's k best untested chunks."""
        best = [rank[c] for c in untested(cid)[:k]]
        return sum(best) / len(best) if best else math.inf

    frontier = list(index.top)
    while frontier and len(tested) < budget:
        deeper = []
        for cid in sorted(frontier, key=promise):  # breadth-first sweep
            hits = 0
            for chunk in untested(cid)[:k]:        # best-first inside
                if len(tested) == budget:
                    break
                tested[chunk] = is_relevant(query, index.chunks[chunk])
                hits += tested[chunk]
                log.append((cid, chunk, tested[chunk]))
            if hits:   # relevant: look closer, at its sub-communities
                deeper += index.children.get(cid, [cid])
            # no hits: the community and its whole subtree are skipped
        frontier = [cid for cid in deeper if untested(cid)]
    return [c for c, ok in tested.items() if ok], log


def map_claims(subquery: str, relevant: list[int], index: Index) -> list:
    """Group relevant chunks by topic; keep only the claims that matter."""
    groups: dict[str, list[int]] = defaultdict(list)
    for chunk in relevant:
        home = [t for t in index.top if chunk in index.members.get(t, [])]
        groups[home[0] if home else "0"].append(chunk)
    claims = []
    for chunk_ids in groups.values():
        sources = "\n".join(f"[{c}] {index.chunks[c]}" for c in chunk_ids)
        reply = json.loads(chat(
            f"Sources:\n{sources}\n\nQuestion: {subquery}\n"
            "Return JSON {'claims': [...]}. Each claim has 'text' (one "
            "factual sentence from the sources that helps answer the "
            "question), 'sources' (list of source numbers) and 'score' "
            "(0-100, how much it helps).",
            as_json=True,
        ))
        claims += reply.get("claims", [])
    return claims


def reduce_answer(expanded: str, claims: list, keep: int = 24) -> str:
    """Rank the claims, keep what fits, and write the answer from them."""
    best = sorted(claims, key=lambda c: -c.get("score", 0))[:keep]
    lines = "\n".join(f"- {c['text']} {c.get('sources', [])}" for c in best)
    return chat(
        f"Claims with source numbers:\n{lines}\n\nQuestion: {expanded}\n"
        "Answer in one paragraph using only these claims. Cite source "
        "numbers in square brackets.",
        max_tokens=400,
    )


def lazy_query(question: str, index: Index, budget: int):
    global STAGE
    STAGE = "refine"
    subqueries, expanded = refine(question, index)
    found: set[int] = set()
    logs, claims = [], []
    for subquery in subqueries:
        STAGE = "match"
        relevant, log = match(subquery, index, budget // len(subqueries))
        logs.append((subquery, log))
        found.update(relevant)
        STAGE = "map"
        claims += map_claims(subquery, relevant, index)
    STAGE = "reduce"
    return subqueries, expanded, found, logs, reduce_answer(expanded, claims)


def main() -> None:
    global STAGE
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    articles = load_articles()
    chunks = [a["title"] + ". " + a["text"] for a in articles]

    start = time.perf_counter()
    index = build_index(chunks)
    print(f"index: {index.graph.number_of_nodes()} concepts, "
          f"{index.graph.number_of_edges()} edges, "
          f"{len(index.top)} topics, "
          f"{sum(len(v) for v in index.children.values())} sub-topics, "
          f"{time.perf_counter() - start:.1f} s")
    print(f"index tokens: chat {USAGE['index', 'chat_in']}, "
          f"embedding {USAGE['index', 'embed']}")

    start = time.perf_counter()
    subqueries, expanded, found, logs, answer = lazy_query(
        QUESTION, index, budget
    )
    seconds = time.perf_counter() - start
    for subquery, log in logs:
        yes = sum(ok for _, _, ok in log)
        trail = " ".join(
            f"{cid}:{articles[c]['id']}{'+' if ok else '-'}"
            for cid, c, ok in log
        )
        print()
        show(f"subquery: {subquery}")
        show(f"  {yes}/{len(log)} relevant  {trail}")
    hits = sum(articles[c]["relevant"] for c in found)
    total = sum(a["relevant"] for a in articles)
    print(f"\nrelevant articles found: {hits} of {total} labelled "
          f"({len(found)} said yes)")
    print()
    show("ANSWER: " + answer)
    print()
    dollars = 0.0
    for stage in ("refine", "match", "map", "reduce"):
        t_in, t_out = USAGE[stage, "chat_in"], USAGE[stage, "chat_out"]
        dollars += t_in * PRICE[CHAT_MODEL]["in"] / 1e6
        dollars += t_out * PRICE[CHAT_MODEL]["out"] / 1e6
        print(f"{stage:<7} {USAGE[stage, 'calls']:>3} calls "
              f"{t_in:>6} in {t_out:>5} out")
    print(f"seconds: {seconds:.1f}   cost: ${dollars:.5f}")


if __name__ == "__main__":
    main()
