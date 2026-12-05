"""The three steps of a memory-backed agent turn, on top of Graphiti.

recall()   -> search the graph for facts about this turn   (no LLM call)
answer()   -> one chat call with those facts in the prompt
remember() -> write the finished turn back as a new episode
"""
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
    SearchFilters,
)

from common import GROUP, LLM_MODEL, day

SYSTEM = (
    "You are Atlas, Lena's assistant. Reply in one or two sentences. "
    "Use only the MEMORY lines. Each line is a fact and the dates it was "
    "true (from .. to); a dash means it is still true. Prefer facts that "
    "are still true today. If Lena tells you something new, confirm it "
    "in a few words."
)
STILL_TRUE = SearchFilters(invalid_at=[[DateFilter(
    comparison_operator=ComparisonOperator.is_null)]])


async def recall(graphiti, text: str, careful: bool = False) -> str:
    """Step 1: fetch facts for this turn. One embedding call, no LLM."""
    if careful:      # fix 1: open facts only, and a wider net
        edges = await graphiti.search(text, group_ids=[GROUP],
                                      num_results=10,
                                      search_filter=STILL_TRUE)
    else:
        edges = await graphiti.search(text, group_ids=[GROUP],
                                      num_results=6)
    return "\n".join(
        f"- {e.fact} ({day(e.valid_at)} .. {day(e.invalid_at)})"
        for e in edges)


async def answer(llm, memory: str, text: str) -> str:
    """Step 2: one ordinary chat call with the memory in the prompt."""
    reply = await llm.chat.completions.create(
        model=LLM_MODEL, temperature=0,
        messages=[{"role": "system",
                   "content": f"{SYSTEM}\n\nMEMORY\n{memory}"},
                  {"role": "user", "content": text}])
    return reply.choices[0].message.content.strip()


async def remember(graphiti, name: str, text: str, reply: str, at,
                   careful: bool = False) -> None:
    """Step 3: the finished turn becomes a new episode."""
    body = f"Lena: {text}"
    if not careful:  # fix 2: the careful loop stores Lena's words only
        body += f"\nAtlas: {reply}"
    await graphiti.add_episode(
        name=name, episode_body=body, source=EpisodeType.message,
        source_description="chat between Lena and Atlas",
        reference_time=at, group_id=GROUP)
