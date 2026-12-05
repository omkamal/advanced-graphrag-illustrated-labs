"""Chapter 10, lab part (b): the Dana Reyes story in Graphiti.

graphiti-core 0.32.1 on an embedded FalkorDB (FalkorDBLite): no server,
no Docker. OpenAI is used for extraction (gpt-6-luna) and embeddings
(text-embedding-3-small); the key is read from OPENAI_API_KEY.

Run:  python graphiti_story.py          (about one minute, a few cents)
"""
import asyncio
import json
import os
import shutil
import textwrap
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")

# --- listing 6: an embedded temporal graph ----------------------------------
from graphiti_core import Graphiti
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.llm_client import LLMConfig, OpenAIClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_filters import (
    ComparisonOperator as Op, DateFilter, SearchFilters)
from redislite.async_falkordb_client import AsyncFalkorDB

HERE = Path(__file__).parent
GROUP = "meridian"            # one graph partition for the whole story
MODEL = os.environ.get("CH10_LLM_MODEL", "gpt-6-luna")  # library default


def open_graph(db_dir):
    db = AsyncFalkorDB(dbfilename=str(db_dir / "meridian.db"))
    driver = FalkorDriver(falkor_db=db, database=GROUP)
    llm = OpenAIClient(LLMConfig(model=MODEL, small_model=MODEL))
    return Graphiti(graph_driver=driver, llm_client=llm)


# --- listing 7: ingest dated episodes ---------------------------------------
async def ingest(graph, episodes):
    """Add each episode; return the wall-clock instant after each write."""
    marks, usage = [], []
    for ep in episodes:
        before = snapshot(graph)
        result = await graph.add_episode(
            name=ep["name"],
            episode_body=ep["body"],
            source_description=ep["source"],
            reference_time=datetime.fromisoformat(ep["reference_time"]),
            source=EpisodeType.text,
            group_id=GROUP,
        )
        marks.append(datetime.now(timezone.utc))
        spent = diff(before, snapshot(graph))
        usage.append({"episode": ep["name"], **spent})
        print(f"{ep['name']}: {len(result.nodes)} entities, "
              f"{len(result.edges)} edges touched, {spent['llm_calls']} LLM "
              f"calls, {spent['input_tokens']} in / "
              f"{spent['output_tokens']} out tokens")
        await asyncio.sleep(2)          # keep the ledger marks well apart
    return marks, usage


def snapshot(graph):
    """Token usage so far, by prompt name: (calls, input, output)."""
    return {name: (u.call_count, u.total_input_tokens, u.total_output_tokens)
            for name, u in graph.token_tracker.get_usage().items()}


def diff(before, after):
    by_prompt = {}
    for name, (calls, tin, tout) in sorted(after.items()):
        c0, i0, o0 = before.get(name, (0, 0, 0))
        if calls > c0:
            by_prompt[name] = {"calls": calls - c0, "input_tokens": tin - i0,
                               "output_tokens": tout - o0}
    return {"llm_calls": sum(p["calls"] for p in by_prompt.values()),
            "input_tokens":
                sum(p["input_tokens"] for p in by_prompt.values()),
            "output_tokens":
                sum(p["output_tokens"] for p in by_prompt.values()),
            "by_prompt": by_prompt}


def count_embedding_tokens(graph):
    """The library does not track embedding tokens; count them at the API."""
    counter = {"calls": 0, "tokens": 0}
    api = graph.embedder.client.embeddings
    original = api.create

    async def counted(*args, **kwargs):
        response = await original(*args, **kwargs)
        counter["calls"] += 1
        counter["tokens"] += response.usage.total_tokens
        return response

    api.create = counted
    return counter


def day(ts):
    return "--" if ts is None else ts.date().isoformat()


def clock(ts):
    return "--" if ts is None else ts.strftime("%H:%M:%S")


def show(edges, title):
    print(title)
    if not edges:
        print("  (nothing)")
    for e in edges:
        print(textwrap.fill(e.fact, width=76, initial_indent="  ",
                            subsequent_indent="  "))
        print(f"      valid_at   {day(e.valid_at):<12}"
              f"invalid_at {day(e.invalid_at)}")
        print(f"      created_at {clock(e.created_at):<12}"
              f"expired_at {clock(e.expired_at)}")


# --- listing 8: point-in-time and replay queries ----------------------------
def window(start_field, end_field, t):
    """Half-open test on one clock: start <= t < end, empty end = open."""
    at_or_before = DateFilter(date=t, comparison_operator=Op.less_than_equal)
    after = DateFilter(date=t, comparison_operator=Op.greater_than)
    empty = DateFilter(comparison_operator=Op.is_null)
    # the outer list is OR, each inner list is AND
    return {start_field: [[at_or_before]], end_field: [[after], [empty]]}


def true_on(when):
    """World clock: valid_at <= when < invalid_at."""
    return SearchFilters(**window("valid_at", "invalid_at", when))


def believed_at(mark):
    """Ledger clock: created_at <= mark < expired_at."""
    return SearchFilters(**window("created_at", "expired_at", mark))


async def ask(graph, question, flt, title):
    edges = await graph.search(question, group_ids=[GROUP], num_results=3,
                               search_filter=flt)
    show(edges, title)


async def main():
    db_dir = HERE / ".falkordb" / "story"
    shutil.rmtree(db_dir, ignore_errors=True)       # a fresh graph each run
    db_dir.mkdir(parents=True)
    episodes = json.loads((HERE / "data" / "episodes.json").read_text())

    graph = open_graph(db_dir)
    await graph.build_indices_and_constraints()
    embedding = count_embedding_tokens(graph)
    try:
        marks, usage = await ingest(graph, episodes)

        edges = await EntityEdge.get_by_group_ids(graph.driver, [GROUP])
        edges.sort(key=lambda e: (e.created_at, e.fact))
        show(edges, "\nEvery edge in the graph, with its four timestamps:")

        q = "Who is the Chief Technology Officer of Meridian Labs?"
        utc = timezone.utc
        await ask(graph, q, true_on(datetime(2026, 2, 20, tzinfo=utc)),
                  "\nTrue on 20 Feb 2026 (world clock):")
        await ask(graph, q, true_on(datetime(2026, 4, 3, tzinfo=utc)),
                  "\nTrue on 3 Apr 2026 (world clock):")
        await ask(graph, q, believed_at(marks[0]),
                  "\nAsserted after episode 1, before episode 2 (ledger):")
        await ask(graph, q, believed_at(marks[-1]),
                  "\nAsserted after the last episode (ledger):")

        total = graph.token_tracker.get_total_usage()
        report = {"library": "graphiti-core 0.32.1", "llm_model": MODEL,
                  "embedding_model": "text-embedding-3-small",
                  "run_utc": marks[-1].isoformat(timespec="seconds"),
                  "per_episode": usage,
                  "llm_total": {"input_tokens": total.input_tokens,
                                "output_tokens": total.output_tokens},
                  "embedding_total": embedding}
        (HERE / "outputs" / "token_usage.json").write_text(
            json.dumps(report, indent=2) + "\n")
        print(f"\nLLM tokens for the whole run: {total.input_tokens} in, "
              f"{total.output_tokens} out ({MODEL})")
        print(f"Embedding tokens: {embedding['tokens']} in "
              f"{embedding['calls']} calls (text-embedding-3-small)")
    finally:
        await graph.close()


if __name__ == "__main__":
    asyncio.run(main())
