"""Baselines for the harness: Microsoft GraphRAG 2.7.1 Local, Global and
DRIFT search on the same index. Runs in the indexing environment:

    work/index-venv/bin/python 08a_graphrag_baselines.py
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import pandas as pd
from graphrag.config.embeddings import (community_full_content_embedding,
                                        entity_description_embedding)
from graphrag.config.load_config import load_config
from graphrag.query.factory import (get_drift_search_engine,
                                    get_global_search_engine,
                                    get_local_search_engine)
from graphrag.query.indexer_adapters import (
    read_indexer_communities, read_indexer_entities,
    read_indexer_relationships, read_indexer_report_embeddings,
    read_indexer_reports, read_indexer_text_units)
from graphrag.utils.api import get_embedding_store, load_search_prompt

ROOT = Path("work/saffron")
LEVEL = 1
cfg = load_config(ROOT)
out = ROOT / "output"
ents, rels, coms, reps, units = (pd.read_parquet(out / f"{n}.parquet")
                                 for n in ("entities", "relationships",
                                           "communities", "community_reports",
                                           "text_units"))
stores = {k: v.model_dump() for k, v in cfg.vector_store.items()}
desc = get_embedding_store(config_args=stores,
                           embedding_name=entity_description_embedding)
full = get_embedding_store(config_args=stores,
                           embedding_name=community_full_content_embedding)
prompt = lambda p: load_search_prompt(cfg.root_dir, p)
entities = read_indexer_entities(ents, coms, LEVEL)
reports = read_indexer_reports(reps, coms, LEVEL)
common = dict(text_units=read_indexer_text_units(units), entities=entities,
              relationships=read_indexer_relationships(rels),
              description_embedding_store=desc,
              response_type="Single paragraph")

engines = {
    "graphrag_local": lambda: get_local_search_engine(
        config=cfg, reports=reports, covariates={"claims": []},
        system_prompt=prompt(cfg.local_search.prompt), **common),
    "graphrag_global": lambda: get_global_search_engine(
        cfg, reports=reports, entities=entities,
        communities=read_indexer_communities(coms, reps),
        response_type="Single paragraph",
        map_system_prompt=prompt(cfg.global_search.map_prompt),
        reduce_system_prompt=prompt(cfg.global_search.reduce_prompt),
        general_knowledge_inclusion_prompt=prompt(
            cfg.global_search.knowledge_prompt)),
}


def drift():
    read_indexer_report_embeddings(reports, full)
    return get_drift_search_engine(
        config=cfg, reports=reports,
        local_system_prompt=prompt(cfg.drift_search.prompt),
        reduce_system_prompt=prompt(cfg.drift_search.reduce_prompt), **common)


async def main():
    qs = json.load(open("data/questions.json"))
    rows = []
    for name, make in {**engines, "graphrag_drift": drift}.items():
        engine = make()
        for q in qs:
            if name == "graphrag_drift" and q["id"] not in ("q1", "q6", "q7"):
                continue                      # DRIFT is the expensive one
            t0 = time.perf_counter()
            r = await engine.search(q["question"])
            answer = r.response if isinstance(r.response, str) else json.dumps(
                r.response, default=str)
            rows.append({"system": name, "id": q["id"], "answer": answer,
                         "llm_calls": r.llm_calls,
                         "prompt_tokens": r.prompt_tokens,
                         "completion_tokens": r.output_tokens,
                         "latency_s": round(time.perf_counter() - t0, 2)})
            print(name, q["id"], r.llm_calls, r.prompt_tokens,
                  r.output_tokens, rows[-1]["latency_s"], flush=True)
    json.dump(rows, open("outputs/08a_graphrag_baselines.json", "w"), indent=1)


asyncio.run(main())
