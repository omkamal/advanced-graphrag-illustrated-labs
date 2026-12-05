"""Step 3 - turn the one dial and measure what each setting buys.

For every relevance-test budget we run the same question five times and
record tokens, dollars, seconds, and how many of the hand-labelled relevant
articles the search found. Writes outputs/budget_sweep.json.

Run:  python 03_budget_sweep.py
"""

import asyncio
import json
import statistics
import time

import itk_query as qtd
from itk_core.usage import usage_callback

from common import OUT, QUESTION, Meter
from lazy_itk import build_index, lazy_answer, models

BUDGETS = [4, 8, 16, 32, 48]
REPEATS = 5


async def one_run(budget, articles, corpus, graph, embeddings, llm, embedder):
    label = {a["id"]: a["relevant"] for a in articles}
    topic = {a["id"]: a["topic"] for a in articles}
    meter = Meter()
    start = time.perf_counter()
    with usage_callback(meter):
        expanded, result, answer = await lazy_answer(
            QUESTION, budget, corpus, graph, embeddings, llm, embedder, meter
        )
    seconds = time.perf_counter() - start

    said_yes = [corpus[i].source for i in result.relevant_chunk_ids]
    hits = [s for s in said_yes if label[s]]

    # Baseline with no relevance tests: the top-`budget` chunks by embedding
    # similarity alone, which is what plain vector RAG would retrieve.
    vector = (await embedder.embed([expanded]))[0]
    top = qtd.rank_chunks(vector, embeddings)[:budget]
    vector_hits = [corpus[i].source for i in top if label[corpus[i].source]]

    test_in, test_out = meter.chat_tokens("search")
    chat_in, chat_out = meter.chat_tokens()
    return {
        "budget": budget,
        "tests": len(result.tests),
        "said_yes": len(said_yes),
        "hits": len(hits),
        "topics": len({topic[s] for s in hits}),
        "vector_hits": len(vector_hits),
        "vector_topics": len({topic[s] for s in vector_hits}),
        "test_tokens": test_in + test_out,
        "answer_tokens": sum(meter.chat_tokens("answer")),
        "chat_in": chat_in,
        "chat_out": chat_out,
        "dollars": meter.dollars,
        "seconds": seconds,
        "answer": answer.report["answer"],
    }


async def main() -> None:
    llm, embedder = models()
    articles, corpus, graph, embeddings, _ = await build_index(embedder)
    relevant_total = sum(a["relevant"] for a in articles)
    topics_total = len({a["topic"] for a in articles if a["relevant"]})

    rows = []
    for budget in BUDGETS:
        runs = [
            await one_run(budget, articles, corpus, graph, embeddings,
                          llm, embedder)
            for _ in range(REPEATS)
        ]
        row = {
            key: statistics.median(run[key] for run in runs)
            for key in runs[0] if key != "answer"
        }
        row["answer"] = runs[0]["answer"]
        row["seconds_all"] = [round(run["seconds"], 1) for run in runs]
        row["hits_all"] = [run["hits"] for run in runs]
        rows.append(row)

    out = {
        "question": QUESTION,
        "relevant_total": relevant_total,
        "topics_total": topics_total,
        "repeats": REPEATS,
        "rows": rows,
    }
    (OUT / "budget_sweep.json").write_text(json.dumps(out, indent=2))

    print(f"labelled relevant articles: {relevant_total} "
          f"in {topics_total} topics; medians of {REPEATS} runs")
    print("budget tests  yes found  range recall topics vector "
          "tokens    cost  secs")
    for r in rows:
        chat = int(r["chat_in"] + r["chat_out"])
        low, high = min(r["hits_all"]), max(r["hits_all"])
        print(f"{int(r['budget']):>6} {int(r['tests']):>5} "
              f"{int(r['said_yes']):>4} {int(r['hits']):>5} "
              f"{low:>3}-{high:<2} {r['hits'] / relevant_total:>6.0%} "
              f"{int(r['topics']):>4}/{topics_total} "
              f"{int(r['vector_hits']):>6} "
              f"{chat:>6} ${r['dollars']:.4f} {r['seconds']:>5.1f}")


if __name__ == "__main__":
    asyncio.run(main())
