"""(f) Same questions, same generator, seven ways to build the context.

Measures LLM calls, tokens, latency and cost per question, and asks a
judge model for a 0-1 score against the reference answer. The GraphRAG
rows come from 08a_graphrag_baselines.py (run in the indexing env).
With --report it reprints the table of the last run without any API call.
"""
import asyncio
import importlib
import json
import sys
import time

from compare_lib import (MODEL, PRICE_IN, PRICE_OUT, client, generate,
                         judge)
from miniliterag import MiniLiteRAG, unit

official = importlib.import_module("02_run_official_literag")


def fresh_embedding(text):            # no cache: time the real API call
    out = client.embeddings.create(model="text-embedding-3-small",
                                   input=text)
    return unit(out.data[0].embedding)


mini = MiniLiteRAG(embed=fresh_embedding)
default = official.make_engine()                 # paper thresholds
recal = official.make_engine(min_relevance_threshold=0.10)


def vector_rag(q):
    ctx = "\n\n".join(mini.top_chunks(mini.embed(q), 5))
    return (*generate(ctx, q), 1)


def mini_literag(q):
    return (*generate(mini.retrieve(q)["context"], q), 1)


def run_official(engine):
    def run(q):
        r = asyncio.run(engine.aquery(q))
        return (r.answer, r.prompt_tokens, r.completion_tokens,
                r.llm_calls)
    return run


SYSTEMS = {"vector_rag_top5": vector_rag,
           "literag_official_default": run_official(default),
           "literag_official_recalibrated": run_official(recal),
           "mini_literag_book": mini_literag}

questions = json.load(open("data/questions.json"))
ref = {q["id"]: q for q in questions}


def run_all():
    rows = []
    for name, fn in SYSTEMS.items():
        fn(questions[0]["question"])                   # warm-up, not timed
        for q in questions:
            t0 = time.perf_counter()
            answer, p, c, calls = fn(q["question"])
            rows.append({"system": name, "id": q["id"], "answer": answer,
                         "llm_calls": calls, "prompt_tokens": p,
                         "completion_tokens": c,
                         "latency_s": round(time.perf_counter() - t0, 2)})
    rows += json.load(open("outputs/08a_graphrag_baselines.json"))
    for r in rows:
        q = ref[r["id"]]
        r["judge"] = judge(q["question"], q["answer"], r["answer"])
        r["cost_usd"] = (r["prompt_tokens"] * PRICE_IN
                         + r["completion_tokens"] * PRICE_OUT)
    json.dump(rows, open("outputs/08_results.json", "w"), indent=1)


if "--report" not in sys.argv:     # --report: reprint the last run's table
    run_all()
rows = json.load(open("outputs/08_results.json"))

mean = lambda xs: sum(xs) / len(xs)
print(f"generator and judge: {MODEL}\nprices: ${PRICE_IN * 1e6:.2f} in / "
      f"${PRICE_OUT * 1e6:.2f} out per 1M tokens\n")
print(f"{'system':29s}  n calls   tokens  latency     cost judge")
for name in dict.fromkeys(r["system"] for r in rows):
    rs = [r for r in rows if r["system"] == name]
    print(f"{name:29s} {len(rs):2d} {mean([r['llm_calls'] for r in rs]):5.0f} "
          f"{mean([r['prompt_tokens'] + r['completion_tokens'] for r in rs]):8.0f} "
          f"{mean([r['latency_s'] for r in rs]):7.2f}s "
          f"${mean([r['cost_usd'] for r in rs]):.5f}  "
          f"{mean([r['judge'] for r in rs]):.2f}")
