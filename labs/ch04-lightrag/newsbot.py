"""Chapter 4 lab: an incremental news chatbot with LightRAG.

Runs the full lifecycle on five tiny articles: build, ask, insert
breaking news, ask again, retract one article, ask a third time.
Prints the graph and the LLM token counts after every step.

    python newsbot.py > outputs/newsbot-run.txt
    python newsbot.py --cache > outputs/newsbot-run-cache-on.txt

The second form leaves LightRAG's answer cache on (the library default)
to show what it does to a question that is asked twice.
"""
import asyncio
import json
import shutil
import sys
import textwrap
import time
from pathlib import Path

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
from lightrag.utils import TokenTracker

HERE = Path(__file__).parent
STORE = HERE / "work" / "newsbot_store"
CACHE_ON = "--cache" in sys.argv
tracker = TokenTracker()          # counts tokens of every LLM call
_seen = {"calls": 0, "prompt": 0, "completion": 0}


def spent(label):
    """Print the LLM tokens used since the previous call to spent()."""
    calls = tracker.call_count - _seen["calls"]
    p = tracker.prompt_tokens - _seen["prompt"]
    c = tracker.completion_tokens - _seen["completion"]
    _seen.update(calls=tracker.call_count, prompt=tracker.prompt_tokens,
                 completion=tracker.completion_tokens)
    print(f"[tokens] {label}: {calls} LLM calls, {p} in + {c} out")


def show(label, text):
    """Print an answer wrapped to the page width."""
    print(label)
    for line in str(text).strip().splitlines():
        print(textwrap.fill(line, 72, initial_indent="  ",
                            subsequent_indent="  "))


async def show_graph(rag, label):
    """Print the entity names and the number of edges in the graph."""
    names = sorted(await rag.get_graph_labels())
    kg = await rag.get_knowledge_graph("*", max_depth=3, max_nodes=200)
    print(f"[graph] {label}: {len(kg.nodes)} nodes, {len(kg.edges)} edges")
    print(textwrap.fill(", ".join(names), 72, initial_indent="  ",
                        subsequent_indent="  "))


def load(name):
    """Return the article texts and their document ids."""
    docs = json.loads((HERE / "data" / name).read_text())
    return [d["text"] for d in docs], [d["id"] for d in docs]


async def main():
    shutil.rmtree(STORE, ignore_errors=True)
    STORE.mkdir(parents=True)

    # ---- Step 0: stand up the instance --------------------------------
    rag = LightRAG(
        working_dir=str(STORE),               # the index lives here
        llm_model_func=gpt_4o_mini_complete,  # extraction + answers
        embedding_func=openai_embed,          # text -> vectors
        enable_llm_cache=CACHE_ON,   # False: never reuse an old answer
        llm_model_kwargs={"token_tracker": tracker},  # for the meter
    )
    await rag.initialize_storages()   # opens the four stores

    # ---- Step 1: the initial index -------------------------------------
    morning_news, morning_ids = load("morning_news.json")
    # one call -> recognize + profile + dedupe -> initial graph
    await rag.ainsert(morning_news, ids=morning_ids,
                      file_paths=[f"{i}.txt" for i in morning_ids])
    print("=== Step 1: initial index (3 morning articles) ===")
    await show_graph(rag, "after the morning batch")
    spent("initial index")

    # ---- Step 2: query before the update -------------------------------
    q = "What is the status of the Acme-Beta deal?"
    hybrid = QueryParam(mode="hybrid",        # dual-level retrieval
                        enable_rerank=False,  # we configured no reranker
                        response_type="Single Paragraph")

    print("\n=== Step 2: query BEFORE the update ===")
    print("Q:", q)
    t0 = time.perf_counter()
    data = await rag.aquery_data(q, param=hybrid)   # retrieval only
    t1 = time.perf_counter()
    kw = data["metadata"]["keywords"]
    found = data["data"]
    print("low-level keywords :", kw["low_level"])
    print("high-level keywords:", kw["high_level"])
    print(f"retrieved: {len(found['entities'])} entities, "
          f"{len(found['relationships'])} relations, "
          f"{len(found['chunks'])} chunks in {t1 - t0:.1f} s")
    spent("retrieval only (keyword call)")
    before = await rag.aquery(q, param=hybrid)
    show("A:", before)
    spent("full query (keyword call + answer call)")
    q_new = "What is the combined company called, and who leads it?"
    print("Q:", q_new)
    show("A:", await rag.aquery(q_new, param=hybrid))
    spent("full query")

    # ---- Step 3: incremental insert ------------------------------------
    breaking_news, breaking_ids = load("breaking_news.json")
    # incremental: only these two documents are processed
    await rag.ainsert(breaking_news, ids=breaking_ids,
                      file_paths=[f"{i}.txt" for i in breaking_ids])
    print("\n=== Step 3: incremental insert (2 breaking articles) ===")
    await show_graph(rag, "after the breaking news")
    spent("incremental insert")

    # ---- Step 4: the same two questions, after ------------------------
    print("\n=== Step 4: the same questions AFTER the update ===")
    print("Q:", q_new)
    show("A:", await rag.aquery(q_new, param=hybrid))
    spent("full query")
    print("Q:", q)
    after = await rag.aquery(q, param=hybrid)
    show("A:", after)
    spent("full query")

    # ---- Step 5: delete and heal ---------------------------------------
    print("\n=== Step 5: retract article am-3 ===")
    q2 = "What did Dana Reyes say about the Beta Inc board?"
    print("Q:", q2)
    show("A (before the delete):", await rag.aquery(q2, param=hybrid))
    spent("full query")
    result = await rag.adelete_by_doc_id("am-3")
    print("[delete]", result.status, "-", result.message)
    await show_graph(rag, "after deleting am-3")
    spent("delete and heal")
    show("A (after the delete):", await rag.aquery(q2, param=hybrid))
    spent("full query")

    print(f"\n[total] {tracker.call_count} LLM calls, "
          f"{tracker.prompt_tokens} in + {tracker.completion_tokens} out"
          " (gpt-4o-mini; embeddings not counted)")
    await rag.finalize_storages()
    print("[store] files in working_dir:")
    print(textwrap.fill(", ".join(sorted(
        p.name for p in STORE.iterdir() if p.is_file())), 72,
        initial_indent="  ", subsequent_indent="  "))


if __name__ == "__main__":
    asyncio.run(main())
