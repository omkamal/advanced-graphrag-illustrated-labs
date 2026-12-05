"""Read the Graphiti memory back with five different search recipes.

Run after 01_graphiti_ingest.py:  .venv/bin/python 02_graphiti_search.py
Output: outputs/02_graphiti_search.txt, outputs/graphiti_query.json
"""
import asyncio
import json

from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_config_recipes import (
    EDGE_HYBRID_SEARCH_CROSS_ENCODER,
    EDGE_HYBRID_SEARCH_NODE_DISTANCE,
    NODE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
    SearchFilters,
)

import meter
from common import GROUP, OUT, Tee, build_graphiti, day, load_conversation
from common import when

meter.install()
say = Tee("02_graphiti_search.txt")


def show(edges, limit=4) -> None:
    for e in edges[:limit]:
        say(f"  {e.fact[:60]:<62}{day(e.valid_at)} .. {day(e.invalid_at)}")


async def main() -> None:
    convo = load_conversation()
    graphiti = build_graphiti()
    questions = {q["id"]: q["text"] for q in convo["questions"]}
    record = {}

    # Recipe 1: the default. BM25 + cosine over facts, fused with RRF.
    say("RECIPE 1  search(): hybrid facts, RRF")
    with meter.phase("query"):
        for qid, text in questions.items():
            edges = await graphiti.search(text, group_ids=[GROUP],
                                          num_results=4)
            say(f"{qid}  {text}")
            show(edges)
            record[qid] = [{"fact": e.fact, "valid_at": day(e.valid_at),
                            "invalid_at": day(e.invalid_at)} for e in edges]

    # Recipe 2: the same search, but only facts that are still open.
    still_true = SearchFilters(invalid_at=[[DateFilter(
        comparison_operator=ComparisonOperator.is_null)]])
    say()
    say("RECIPE 2  search() + filter: invalid_at IS NULL")
    with meter.phase("query-extra"):
        edges = await graphiti.search(questions["q1"], group_ids=[GROUP],
                                      num_results=4,
                                      search_filter=still_true)
    say(f"q1  {questions['q1']}")
    show(edges)

    # Recipe 3: an as-of question. Keep facts valid on 15 Feb 2026.
    asof = when("2026-02-15T00:00:00+00:00")
    op = ComparisonOperator
    started = DateFilter(date=asof, comparison_operator=op.less_than_equal)
    ended_later = DateFilter(date=asof, comparison_operator=op.greater_than)
    never_ended = DateFilter(comparison_operator=op.is_null)
    in_february = SearchFilters(valid_at=[[started]],
                                invalid_at=[[ended_later], [never_ended]])
    say()
    say("RECIPE 3  search() + filter: valid on 2026-02-15")
    with meter.phase("query-extra"):
        edges = await graphiti.search(questions["q5"], group_ids=[GROUP],
                                      num_results=4,
                                      search_filter=in_february)
    say(f"q5  {questions['q5']}")
    show(edges)

    # Recipe 4: rerank by graph distance from one node (here: Lena).
    nodes = await EntityNode.get_by_group_ids(graphiti.driver, [GROUP])
    lena = next(n for n in nodes if n.name == "Lena Ortiz")
    say()
    say("RECIPE 4  search_(): facts reranked by distance from 'Lena Ortiz'")
    with meter.phase("query-extra"):
        found = await graphiti.search_(
            "client calls", config=EDGE_HYBRID_SEARCH_NODE_DISTANCE,
            group_ids=[GROUP], center_node_uuid=lena.uuid)
    show(found.edges)

    # Recipe 5: entity nodes instead of facts.
    node_recipe = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)
    node_recipe.limit = 3
    say()
    say("RECIPE 5  search_(): entity nodes, RRF")
    with meter.phase("query-extra"):
        found = await graphiti.search_("Dana Reyes", config=node_recipe,
                                       group_ids=[GROUP])
    for node in found.nodes:
        summary = " ".join(node.summary.split())
        say(f"  {node.name}: {summary[:60]}")

    # Recipe 6: add breadth-first search and a cross-encoder reranker.
    cross = EDGE_HYBRID_SEARCH_CROSS_ENCODER.model_copy(deep=True)
    cross.limit = 4
    say()
    say("RECIPE 6  search_(): BM25 + cosine + BFS, cross-encoder rerank")
    with meter.phase("query-rerank"):
        found = await graphiti.search_(questions["q1"], config=cross,
                                       group_ids=[GROUP])
    for e, score in zip(found.edges, found.edge_reranker_scores):
        say(f"  {score:.3f}  {e.fact[:54]:<56}"
            f"{day(e.valid_at)} .. {day(e.invalid_at)}")

    say()
    say("tokens (this lab's meter):")
    say("  " + meter.line("query") + "   <- 5 questions, recipe 1")
    say("  " + meter.line("query-rerank") + "   <- 1 question, recipe 6")
    (OUT / "graphiti_query.json").write_text(json.dumps(
        {"meter": meter.snapshot(), "answers": record}, indent=2))
    say.save()
    await graphiti.close()


asyncio.run(main())
