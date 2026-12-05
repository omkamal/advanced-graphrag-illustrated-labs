"""Step 2 - answer one question under a relevance-test budget.

Run:  python 02_query.py 16        (16 = the relevance-test budget)
"""

import asyncio
import sys
import textwrap
import time

from itk_core.usage import usage_callback

from common import QUESTION, Meter, show
from lazy_itk import build_index, lazy_answer, models


async def main() -> None:
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    llm, embedder = models()
    articles, corpus, graph, embeddings, _ = await build_index(embedder)
    title = {a["id"]: a["title"] for a in articles}

    meter = Meter()
    start = time.perf_counter()
    with usage_callback(meter):
        expanded, result, answer = await lazy_answer(
            QUESTION, budget, corpus, graph, embeddings, llm, embedder, meter
        )
    seconds = time.perf_counter() - start

    show("question: " + QUESTION)
    show("expanded: " + expanded)
    print(f"budget: {budget}   tests run: {len(result.tests)}   "
          f"relevant: {len(result.relevant_chunk_ids)}")
    print(f"groups of relevant chunks for the map step: {len(result.themes)}")
    for test in result.tests:
        source = corpus[test.chunk_id].source
        short = textwrap.shorten(title[source], 54, placeholder="...")
        print(f"  {test.label:<12} {test.response:<3} {source}  {short}")
    print()
    show("ANSWER: " + answer.report["answer"])
    print()
    for key, calls, t_in, t_out in meter.rows():
        print(f"{key:<18} {calls:>3} calls {t_in:>6} in {t_out:>5} out")
    print(f"seconds: {seconds:.1f}   cost: ${meter.dollars:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
