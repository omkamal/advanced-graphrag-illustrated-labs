"""Chapter 10, lab part (b): how repeatable is the write path?

Runs the three-episode story several times, each in a fresh embedded graph,
and tabulates what the March announcement did to the February edge.
Extraction and contradiction detection are LLM calls, so the answer is a
distribution, not a constant.

Run:  python repeat_check.py 8
      python repeat_check.py 8 data/episodes_explicit.json
      CH10_LLM_MODEL=gpt-6-sol python repeat_check.py 8
"""
import asyncio
import contextlib
import io
import json
import shutil
import sys

from graphiti_core.edges import EntityEdge

from graphiti_story import GROUP, HERE, MODEL, day, ingest, open_graph


async def one_run(i, episodes):
    db_dir = HERE / ".falkordb" / f"repeat-{i}"
    shutil.rmtree(db_dir, ignore_errors=True)
    db_dir.mkdir(parents=True)
    graph = open_graph(db_dir)
    await graph.build_indices_and_constraints()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, usage = await ingest(graph, episodes)
        edges = await EntityEdge.get_by_group_ids(graph.driver, [GROUP])
        edges.sort(key=lambda e: e.created_at)     # episode 1 first
    finally:
        await graph.close()
    old = [e for e in edges if "Dana" in e.fact and "Meridian" in e.fact
           and "board" not in e.fact.lower()]
    board = [e for e in edges if "board" in e.fact.lower()]
    return {
        "run": i,
        "edges": len(edges),
        "march_llm_calls": usage[1]["llm_calls"],
        "old_edge_invalid_at": day(old[0].invalid_at) if old else "missing",
        "board_edge_invalid_at":
            day(board[0].invalid_at) if board else "missing",
        "open_cto_edges": sum(1 for e in edges if e.invalid_at is None
                              and "chief technology" in e.fact.lower()),
        "input_tokens": sum(u["input_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
        "llm_calls_per_episode": [u["llm_calls"] for u in usage],
        "facts": [[day(e.valid_at), day(e.invalid_at), e.fact]
                  for e in edges],
    }


async def main(n, path):
    episodes = json.loads(path.read_text())
    rows = [await one_run(i, episodes) for i in range(1, n + 1)]
    print(f"{n} runs, {MODEL}, graphiti-core 0.32.1, {path.name}")
    print("run  edges  March   old CTO edge   board seat   open CTO   "
          "tokens")
    print("            calls   invalid_at     invalid_at   edges      "
          "in/out")
    for r in rows:
        print(f"{r['run']:>3}  {r['edges']:>5}  {r['march_llm_calls']:>5}   "
              f"{r['old_edge_invalid_at']:<14} "
              f"{r['board_edge_invalid_at']:<12} "
              f"{r['open_cto_edges']:>5}      "
              f"{r['input_tokens']}/{r['output_tokens']}")
    closed = sum(r["old_edge_invalid_at"] == "2026-03-16" for r in rows)
    kept = sum(r["board_edge_invalid_at"] == "--" for r in rows)
    print(f"\nOld edge closed at 2026-03-16 in {closed} of {n} runs.")
    print(f"Board seat left open (correctly) in {kept} of {n} runs.")
    out = HERE / "outputs" / f"part_b_repeat_{MODEL}_{path.stem}.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    source = sys.argv[2] if len(sys.argv) > 2 else "data/episodes.json"
    asyncio.run(main(runs, HERE / source))
