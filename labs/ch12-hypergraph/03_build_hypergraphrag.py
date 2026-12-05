"""Part (b), step 1: build a knowledge hypergraph with HyperGraphRAG.

One call, rag.insert(...), does the n-ary relation extraction, writes the
bipartite graph, and fills three vector stores (entities, hyperedges,
chunks). We build twice: once exactly as the library ships, once with the
"gleaning" re-prompts switched off, and open each graph file with plain
NetworkX to look inside.
"""
import json
import shutil

import networkx as nx

from common import (METER, OUT, WORK, Tee, embed_for_library,
                    llm_for_library, load_corpus, use_upstream)

use_upstream()                 # put the pinned clone on sys.path
from hypergraphrag import HyperGraphRAG            # noqa: E402
from hypergraphrag.utils import EmbeddingFunc      # noqa: E402

say = Tee("03_build_hypergraphrag.txt")
docs = [d["text"] for d in load_corpus()]


def build(name, **options):
    index_dir = WORK / name
    shutil.rmtree(index_dir, ignore_errors=True)   # a clean build
    rag = HyperGraphRAG(
        working_dir=str(index_dir),
        llm_model_func=llm_for_library,     # gpt-4o-mini, metered
        embedding_func=EmbeddingFunc(
            embedding_dim=1536, max_token_size=8192,
            func=embed_for_library),
        **options)
    METER.label = f"build:{name}"
    rag.insert(docs)               # <- the whole index build
    # the store is an ordinary graph file: open it with NetworkX
    return nx.read_graphml(
        index_dir / "graph_chunk_entity_relation.graphml")


def report(name, G):
    hyper = [n for n, d in G.nodes(data=True) if d["role"] == "hyperedge"]
    ents = [n for n, d in G.nodes(data=True) if d["role"] == "entity"]
    arity = sorted(G.degree(h) for h in hyper)
    llm = METER.total(f"build:{name}", "llm")
    emb = METER.total(f"build:{name}", "embed")
    say(f"=== build '{name}' ===")
    say(f"hyperedge nodes: {len(hyper)}   entity nodes: {len(ents)}"
        f"   membership edges: {G.number_of_edges()}")
    say(f"arity: min {arity[0]}, median {arity[len(arity) // 2]}, "
        f"max {arity[-1]};  joining 3+ entities: "
        f"{sum(a >= 3 for a in arity)} of {len(arity)};  "
        f"joining only 1: {sum(a == 1 for a in arity)}")
    say(f"LLM calls: {llm['calls']}   prompt tokens: {llm['prompt']}"
        f"   completion tokens: {llm['completion']}")
    say(f"embedding calls: {emb['calls']}   embedding tokens: "
        f"{emb['prompt']}")
    say("")
    for i, h in enumerate(hyper, 1):
        members = sorted(m.strip('"') for m in G[h])
        text = h.replace("<hyperedge>", "").strip('"')
        say(f"H{i:02d} weight={G.nodes[h]['weight']:g} "
            f"arity={len(members)}")
        say(f"    {text}")
        say(f"    members: {' | '.join(members)}")
    say("")
    return {"hyperedges": len(hyper), "entities": len(ents),
            "memberships": G.number_of_edges(), "llm_calls": llm["calls"],
            "llm_prompt_tokens": llm["prompt"],
            "llm_completion_tokens": llm["completion"],
            "embedding_tokens": emb["prompt"]}


say(f"documents: {len(docs)}   words: "
    f"{sum(len(d.split()) for d in docs)}")
say("")
stats = {
    "lean": report("lean",
                   build("lean", entity_extract_max_gleaning=0)),
    "shipped": report("shipped", build("shipped")),   # defaults
}
(OUT / "build_stats.json").write_text(json.dumps(stats, indent=2))
