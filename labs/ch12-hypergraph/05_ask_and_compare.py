"""Part (b), step 3: the same eight questions, six ways.

  vector        plain vector RAG: top-2 documents by cosine similarity
  triples       a from-scratch binary graph: retrieved triples only
  triples_all   the same graph, but EVERY triple handed to the model
  hyperedges    HyperGraphRAG's retrieved n-ary facts only (no source text)
  hypergraphrag HyperGraphRAG end to end, lean build, top_k=5
  shipped       HyperGraphRAG end to end, default build, default top_k=60

Every API call is metered. Answers are scored by a transparent keyword
check (data/questions.json) and printed in full so you can judge them.
"""
import contextlib
import io
import json
import re

import numpy as np
import tiktoken

from common import (METER, OUT, WORK, Tee, chat, embed, embed_for_library,
                    llm_for_library, load_corpus, load_questions,
                    use_upstream)

use_upstream()
from hypergraphrag import HyperGraphRAG, QueryParam     # noqa: E402
from hypergraphrag.utils import EmbeddingFunc           # noqa: E402

say = Tee("05_ask_and_compare.txt")
docs = [d["text"] for d in load_corpus()]
questions = load_questions()
enc = tiktoken.get_encoding("o200k_base")
SYSTEM = ("Answer the question in one or two sentences using only the "
          "context. If the context does not contain the answer, say that "
          "you do not know.")
STYLE = "One or two sentences"


def answer_from(context, question):
    return chat(f"Context:\n{context}\n\nQuestion: {question}", SYSTEM)


# ---------- baseline 1: plain vector RAG --------------------------------
METER.label = "build:vector"
doc_vec = embed(docs)


def vector_context(question, k=2):
    sims = doc_vec @ embed([question])[0]
    return "\n".join(docs[i] for i in np.argsort(-sims)[:k])


# ---------- baseline 2: binary triples, from scratch --------------------
METER.label = "build:triples"
triples = []
for doc in docs:
    reply = chat("Extract every fact in the text as subject | predicate | "
                 "object triples, one per line. Use the full names of "
                 "entities, never pronouns. Output only the triples.\n\n"
                 "Text: " + doc, max_tokens=600)
    for line in reply.splitlines():
        parts = [p.strip(" ()") for p in line.split("|")]
        if len(parts) == 3:
            triples.append(tuple(parts))
nodes = sorted({t[0] for t in triples} | {t[2] for t in triples})
node_vec = embed(nodes)
triple_vec = embed([" ".join(t) for t in triples])


def show(indexes):
    return "\n".join("(" + " | ".join(triples[i]) + ")" for i in indexes)


def triple_context(question, k=5):
    q = embed([question])[0]
    hit_nodes = {nodes[i] for i in np.argsort(-(node_vec @ q))[:k]}
    hit = set(np.argsort(-(triple_vec @ q))[:k])          # triple lane
    hit |= {i for i, t in enumerate(triples)              # entity lane
            if t[0] in hit_nodes or t[2] in hit_nodes}
    return show(sorted(hit))


# ---------- HyperGraphRAG: reopen the two indexes built in step 1 -------
def open_index(name):
    return HyperGraphRAG(
        working_dir=str(WORK / name), enable_llm_cache=False,
        llm_model_func=llm_for_library,
        embedding_func=EmbeddingFunc(
            embedding_dim=1536, max_token_size=8192,
            func=embed_for_library))


lean, shipped = open_index("lean"), open_index("shipped")
library_stdout = io.StringIO()          # the library prints its query plan


def hyperedge_context(question):
    """Retrieved n-ary facts only: the 'Relationships' table."""
    with contextlib.redirect_stdout(library_stdout):
        ctx = lean.query(
            question, QueryParam(top_k=5, only_need_context=True))
    return ctx.split(
        "-----Relationships-----")[1].split("-----Sources")[0]


def ask_library(rag, question, **params):
    with contextlib.redirect_stdout(library_stdout):
        return rag.query(
            question, QueryParam(response_type=STYLE, **params))


METHODS = {
    "vector": lambda q: answer_from(vector_context(q), q),
    "triples": lambda q: answer_from(triple_context(q), q),
    "triples_all": lambda q: answer_from(show(range(len(triples))), q),
    "hyperedges": lambda q: answer_from(hyperedge_context(q), q),
    "hypergraphrag": lambda q: ask_library(lean, q, top_k=5),
    "shipped": lambda q: ask_library(shipped, q),
}


# --- scoring: every 'must' pattern present, no 'must_not' ---
def correct(answer, item):
    text = re.sub(r"(?<=\d)[, ](?=\d{3})", "", answer.lower())
    return (all(re.search(p, text) for p in item["must"])
            and not any(re.search(p, text)
                        for p in item["must_not"]))


results = {m: {"correct": 0, "plan_tokens": 0, "answer_tokens": 0,
               "completion_tokens": 0, "llm_calls": 0, "answers": {}}
           for m in METHODS}
for item in questions:
    say(f"\n{item['id']}  {item['question']}")
    for method, ask in METHODS.items():
        METER.label = f"query:{method}:{item['id']}"
        answer = " ".join(ask(item["question"]).split())
        ok = correct(answer, item)
        calls = [row for row in METER.rows if row["label"] == METER.label
                 and row["kind"] == "llm"]
        r = results[method]
        r["correct"] += ok
        r["answer_tokens"] += calls[-1]["prompt"]     # the generation call
        r["plan_tokens"] += sum(c["prompt"] for c in calls[:-1])
        r["completion_tokens"] += sum(c["completion"] for c in calls)
        r["llm_calls"] += len(calls)
        r["answers"][item["id"]] = {"answer": answer, "correct": bool(ok)}
        say(f"  [{'ok' if ok else 'XX'}] {method:13s} {answer}")

# ---------- how big is the context each retriever hands over? -----------
q1 = questions[0]["question"]
METER.label = "aux"
with contextlib.redirect_stdout(library_stdout):
    full_lean = lean.query(q1, QueryParam(top_k=5, only_need_context=True))
    full_shipped = shipped.query(q1, QueryParam(only_need_context=True))
context_tokens = {
    "vector": len(enc.encode(vector_context(q1))),
    "triples": len(enc.encode(triple_context(q1))),
    "triples_all": len(enc.encode(show(range(len(triples))))),
    "hyperedges": len(enc.encode(hyperedge_context(q1))),
    "hypergraphrag": len(enc.encode(full_lean)),
    "shipped": len(enc.encode(full_shipped)),
}

n = len(questions)
say("\n" + "=" * 72)
say("prompt tokens per question, averaged over the eight questions")
say(f"{'method':14s}{'correct':>8s}{'LLM calls':>10s}{'query plan':>12s}"
    f"{'answer':>8s}{'total':>7s}{'context (Q1)':>14s}")
for method, r in results.items():
    r["context_tokens_q1"] = context_tokens[method]
    plan, ans = r["plan_tokens"] / n, r["answer_tokens"] / n
    say(f"{method:14s}{r['correct']:>5d}/{n}{r['llm_calls'] / n:>10.0f}"
        f"{plan:>12.0f}{ans:>8.0f}{plan + ans:>7.0f}"
        f"{context_tokens[method]:>14d}")

build = {name: METER.total(f"build:{name}") for name in ("vector", "triples")}
say("")
say(f"triples extracted: {len(triples)} over {len(nodes)} entities")
for name, t in build.items():
    say(f"index build '{name}': {t['calls']} API calls, "
        f"{t['prompt']} prompt + {t['completion']} completion tokens")

(OUT / "results.json").write_text(json.dumps(
    {"methods": results, "build": build, "n_questions": n,
     "triples": triples}, indent=2))
first_plan = library_stdout.getvalue().split("<|COMPLETE|>")[0]
(OUT / "05_library_query_plan_q1.txt").write_text(first_plan.strip() + "\n")
