"""The official LiteRAG engine on the authors' own DistComp D40 sample
(40 documents, 32 questions with reference answers, shipped in the repo).

The shipped vectors are gemini-embedding-001. This lab uses OpenAI, so we
re-embed entities, community reports and text units once with
text-embedding-3-small into a fresh LanceDB, then run the 32 questions.
With --report it reprints the tables of the last run without any API call.
"""
import asyncio
import json
import shutil
import sys
import time
from pathlib import Path

import lancedb
import numpy as np
import pandas as pd
from openai import OpenAI

from literag import LiteRAG, LiteRAGConfig

SRC = Path("_upstream/LiteRAG/example-data")
WORK = Path("work/doc40")
EMB, MODEL = "text-embedding-3-small", "gpt-4o-mini"
client = OpenAI()
import compare_lib as harness


def embed(texts):
    vecs = []
    for i in range(0, len(texts), 64):
        out = client.embeddings.create(model=EMB, input=texts[i:i + 64])
        vecs += [d.embedding for d in out.data]
    return vecs


def build_vectors():
    WORK.mkdir(parents=True, exist_ok=True)
    for f in ("entities", "relationships", "communities",
              "community_reports", "text_units"):
        shutil.copy(SRC / "doc40/output" / f"{f}.parquet", WORK)
    db = lancedb.connect(str(WORK / "lancedb"))
    read = lambda n: pd.read_parquet(WORK / f"{n}.parquet")
    ents, reps, units = (read("entities"), read("community_reports"),
                         read("text_units"))
    jobs = {"default-entity-description":
            (ents.id, ents.title + ":" + ents.description.fillna("")),
            "default-community-full_content": (reps.id, reps.full_content),
            "default-text_unit-text": (units.id, units.text)}
    for name, (ids, texts) in jobs.items():
        texts = [t[:20000] for t in texts]
        rows = [{"id": i, "text": t, "vector": v}
                for i, t, v in zip(ids, texts, embed(texts))]
        db.create_table(name, rows, mode="overwrite")
        print(f"embedded {len(rows):4d} rows into {name}")


def engine(**kw):
    import os
    cfg = LiteRAGConfig(
        data_dir=str(WORK), api_key=os.environ["OPENAI_API_KEY"],
        use_litellm=True, litellm_base_url="https://api.openai.com/v1",
        llm_model=MODEL, embedding_model=EMB,
        signal_amplification_factor=0.25, response_temperature=0.0, **kw)
    e = LiteRAG(cfg)
    e.initialize()
    return e


def run_all():
    if not (WORK / "lancedb").exists():
        build_vectors()
    questions = json.load(open(SRC / "40docs.json"))
    variants = {
        "literag_repo_config": engine(max_context_tokens=10000),
        "literag_budget_2000": engine(max_context_tokens=2000),
        "literag_budget_2000_recal": engine(max_context_tokens=2000,
                                            min_relevance_threshold=0.10),
    }
    probe = variants["literag_repo_config"]
    rows = []
    for qid, q in questions.items():
        t0 = time.perf_counter()
        qv = np.array(embed([q["question"]])[0])
        hits = probe.vector_store.similarity_search(
            "default-text_unit-text", qv, k=5)
        ctx = "\n\n".join(probe.graph_data.text_units[i] for i, _ in hits)
        ans, p, c = harness.generate(ctx, q["question"])
        rows.append(dict(system="vector_rag_top5", id=qid, answer=ans,
                         prompt_tokens=p, completion_tokens=c, anchors=0,
                         explored=0, latency_s=time.perf_counter() - t0))
        for name, eng in variants.items():
            r = asyncio.run(eng.aquery(q["question"]))
            rows.append(dict(system=name, id=qid, answer=r.answer,
                             prompt_tokens=r.prompt_tokens,
                             completion_tokens=r.completion_tokens,
                             anchors=len(r.anchors),
                             explored=len(r.ranked_entities),
                             latency_s=r.latency_ms / 1000))
    for r in rows:
        q = questions[r["id"]]
        r["judge"] = harness.judge(q["question"], q["ground_truth"],
                                   r["answer"])
    # The answers paraphrase the authors' sample texts, so the full rows stay
    # in a git-ignored file; the tracked file keeps the measurements only.
    json.dump(rows, open("outputs/09_distcomp40_answers.json", "w"), indent=1)
    slim = [{k: v for k, v in r.items() if k != "answer"} for r in rows]
    json.dump(slim, open("outputs/09_distcomp40.json", "w"), indent=1)


def report():
    rows = json.load(open("outputs/09_distcomp40.json"))
    mean = lambda xs: sum(xs) / len(xs)
    by = {}
    for r in rows:
        by.setdefault(r["system"], []).append(r)
    print(f"DistComp D40 sample, {len(rows) // len(by)} questions; "
          f"generator and judge {MODEL},\nembeddings {EMB}\n")
    print(f"{'system':26s} tokens latency anchors entities  judge")
    for name, rs in by.items():
        tok = mean([r["prompt_tokens"] + r["completion_tokens"] for r in rs])
        print(f"{name:26s} {tok:6.0f} {mean([r['latency_s'] for r in rs]):6.2f}s "
              f"{mean([r['anchors'] for r in rs]):7.1f} "
              f"{mean([r['explored'] for r in rs]):8.1f}  "
              f"{mean([r['judge'] for r in rs]):.3f}")
    print(f"\n{'judge score by category':26s} literal   local  global   drift")
    for name, rs in by.items():
        cat = [mean([r["judge"] for r in rs if r["id"].startswith(k + "_")])
               for k in ("lc", "lr", "g", "d")]
        print(f"{name:26s} " + " ".join(f"{x:7.2f}" for x in cat))
    none = sum(r["anchors"] == 0 for r in by["literag_repo_config"])
    print(f"\nquestions on which the engine found no anchor: {none}")


if __name__ == "__main__":
    if "--report" not in sys.argv:  # --report: reprint the last run's table
        run_all()
    report()
