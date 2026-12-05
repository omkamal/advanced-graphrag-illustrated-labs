"""Chapter 3 lab, step 2: one index, three lenses.

Loads the Parquet tables written by 01-build-index.sh and runs Global,
Local and DRIFT search over them with the graphrag Python API.

    GRAPHRAG_API_KEY=$OPENAI_API_KEY \
        .venv/bin/python 02_three_lenses.py > outputs/02-three-lenses.txt
"""
import asyncio
import textwrap
from pathlib import Path

import pandas as pd
from graphrag.config.embeddings import (
    community_full_content_embedding, entity_description_embedding,
)
from graphrag.config.load_config import load_config
from graphrag.config.models.drift_search_config import DRIFTSearchConfig
from graphrag.query.indexer_adapters import (
    read_indexer_communities, read_indexer_entities,
    read_indexer_relationships, read_indexer_report_embeddings,
    read_indexer_reports, read_indexer_text_units,
)
from graphrag.query.structured_search.drift_search.drift_context import (
    DRIFTSearchContextBuilder,
)
from graphrag.query.structured_search.drift_search.search import DRIFTSearch
from graphrag.query.structured_search.global_search.community_context import (
    GlobalCommunityContext,
)
from graphrag.query.structured_search.global_search.search import GlobalSearch
from graphrag.query.structured_search.local_search.mixed_context import (
    LocalSearchMixedContext,
)
from graphrag.query.structured_search.local_search.search import LocalSearch
from graphrag.utils.api import get_embedding_store
from graphrag_llm.completion import create_completion
from graphrag_llm.embedding import create_embedding

ROOT = Path(__file__).parent / "work" / "ragtest"
INPUT_DIR = ROOT / "output"


def show(text, width=72):
    """Print a long answer wrapped, so the transcript stays readable."""
    for para in str(text).strip().splitlines():
        print(textwrap.fill(para, width) if para.strip() else "")


def bill(label, result):
    """Print what one search cost: LLM calls and tokens."""
    print(f"[cost] {label}: {result.llm_calls} LLM calls, "
          f"{result.prompt_tokens} in + {result.output_tokens} out, "
          f"{result.completion_time:.1f} s")


async def main():
    # ---- models and tokenizer, as declared in settings.yaml -----------
    config = load_config(ROOT)
    chat_model = create_completion(
        config.get_completion_model_config("default_completion_model"))
    text_embedder = create_embedding(
        config.get_embedding_model_config("default_embedding_model"))
    tokenizer = chat_model.tokenizer

    # ---- step 1: load what `graphrag index` produced -------------------
    entity_df = pd.read_parquet(INPUT_DIR / "entities.parquet")
    community_df = pd.read_parquet(INPUT_DIR / "communities.parquet")
    relationship_df = pd.read_parquet(INPUT_DIR / "relationships.parquet")
    text_unit_df = pd.read_parquet(INPUT_DIR / "text_units.parquet")
    report_df = pd.read_parquet(INPUT_DIR / "community_reports.parquet")

    COMMUNITY_LEVEL = 1   # how deep into the Leiden hierarchy to read

    entities = read_indexer_entities(
        entity_df, community_df, COMMUNITY_LEVEL)
    relationships = read_indexer_relationships(relationship_df)
    text_units = read_indexer_text_units(text_unit_df)
    communities = read_indexer_communities(community_df, report_df)
    reports = read_indexer_reports(
        report_df, community_df, COMMUNITY_LEVEL)

    # the two vector tables the searches need (LanceDB, in output/)
    description_store = get_embedding_store(
        config.vector_store, entity_description_embedding)
    report_store = get_embedding_store(
        config.vector_store, community_full_content_embedding)
    # attach report vectors -> the DRIFT Primer can rank reports
    read_indexer_report_embeddings(reports, report_store)

    print("=== The index ===")
    print(f"{len(text_units)} TextUnits, {len(entities)} entities, "
          f"{len(relationships)} relationships")
    for level, group in community_df.groupby("level"):
        print(f"level {level}: {len(group)} communities, sizes "
              f"{sorted(group['size'].tolist(), reverse=True)}")
    print(f"reports loaded at COMMUNITY_LEVEL={COMMUNITY_LEVEL}: "
          f"{len(reports)}")
    for r in reports:
        print(f"  community {r.community_id}: {r.title}")

    # ---- step 2: Global Search -----------------------------------------
    global_search = GlobalSearch(
        model=chat_model,
        context_builder=GlobalCommunityContext(
            community_reports=reports, communities=communities,
            entities=entities, tokenizer=tokenizer,
        ),
        tokenizer=tokenizer,
        context_builder_params={
            "use_community_summary": False,  # map over the full reports
            "max_context_tokens": 1500,      # a small map window, so six
        },                                   # reports need several calls
        map_llm_params={"temperature": 0.0},
        reduce_llm_params={"temperature": 0.0},
        json_mode=False,   # as the library's own factory sets it (3.3.0)
        response_type="single paragraph",
    )
    q_global = "What are the main themes in this corpus?"
    result = await global_search.search(q_global)

    print("\n=== Global Search ===")
    print("Q:", q_global)
    for i, batch in enumerate(result.map_responses):
        for point in batch.response:
            print(f"  map call {i}: score {point['score']:>3}  "
                  f"{point['answer'][:46]}...")
    print("A:")
    show(result.response)
    bill("global", result)

    # a narrower question, to watch the helpfulness filter do its job
    q_narrow = "Which sports teams are mentioned in this corpus?"
    result = await global_search.search(q_narrow)
    print("\nQ:", q_narrow)
    for i, batch in enumerate(result.map_responses):
        for point in batch.response:
            print(f"  map call {i}: score {point['score']:>3}  "
                  f"{point['answer'][:46]}")
    print("A:")
    show(result.response)
    bill("global, off-topic question", result)

    # ---- step 3: Local Search ------------------------------------------
    local_search = LocalSearch(
        model=chat_model,
        context_builder=LocalSearchMixedContext(
            entities=entities, relationships=relationships,
            text_units=text_units, community_reports=reports,
            entity_text_embeddings=description_store,  # cosine target
            text_embedder=text_embedder, tokenizer=tokenizer,
        ),
        tokenizer=tokenizer,
        context_builder_params={
            "top_k_mapped_entities": 5,   # the access points
            "text_unit_prop": 0.5,        # half the window: TextUnits
            "community_prop": 0.15,       # 15 percent: reports
            "max_context_tokens": 12000,  # the whole window, B
        },
        response_type="single paragraph",
    )
    q_local = "What side effects were reported for Zelvar in HALO-2?"
    result = await local_search.search(q_local)

    print("\n=== Local Search ===")
    print("Q:", q_local)
    ctx = result.context_data
    print("access points:")
    print("  " + ", ".join(ctx["entities"]["entity"].head(5)))
    print("context rows :", {k: len(v) for k, v in ctx.items()})
    print("A:")
    show(result.response)
    bill("local", result)

    # ---- step 4: DRIFT Search ------------------------------------------
    drift_params = DRIFTSearchConfig(
        primer_folds=1,        # Primer ensemble folds
        drift_k_followups=3,   # follow-ups run per round
        n_depth=2,             # drill-down rounds
    )
    drift_search = DRIFTSearch(
        model=chat_model,
        context_builder=DRIFTSearchContextBuilder(
            model=chat_model, text_embedder=text_embedder,
            config=drift_params,
            entities=entities, relationships=relationships,
            reports=reports,                # the Primer reads these
            text_units=text_units,          # the follow-up loop reads these
            entity_text_embeddings=description_store,
            tokenizer=tokenizer,
        ),
        tokenizer=tokenizer,
    )
    q_drift = ("How did supply-chain disruptions affect Northwind "
               "Pharma's third quarter?")
    # one call runs Primer -> follow-up loop -> consolidation
    result = await drift_search.search(q_drift)

    print("\n=== DRIFT Search ===")
    print("Q:", q_drift)
    tree = drift_search.query_state.serialize(include_context=False)
    parent = {e["target"]: e["source"] for e in tree["edges"]}
    for node in tree["nodes"]:
        status = "answered" if node.get("answer") else "not run "
        up = parent.get(node["id"], "-")
        print(f"  {node['id']:>2} (from {up!s:>2}) {status} "
              f"{node.get('score')!s:>4}  {node['query'][:44]}")
    done = sum(1 for n in tree["nodes"] if n.get("answer"))
    print(f"  {len(tree['nodes'])} nodes: {done} answered, "
          f"{len(tree['nodes']) - done} proposed but never run")
    print("A:")
    show(result.response)
    bill("drift", result)
    print("[cost] drift by phase:", result.llm_calls_categories)


if __name__ == "__main__":
    asyncio.run(main())
