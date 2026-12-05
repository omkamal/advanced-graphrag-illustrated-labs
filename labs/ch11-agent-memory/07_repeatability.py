"""Ask the same question of the same graph from ten fresh processes.

Hybrid search fuses two ranked lists, and the top six of the fused list
can differ from process to process. This script counts how often, and
what the agent then answers. It does not say why: for that, see
10_retrieval_diagnostic.py (the fusion step is deterministic; the keyword
list from the embedded database is what changes).

Run after 01_graphiti_ingest.py:  .venv/bin/python 07_repeatability.py
Output: outputs/07_repeatability.txt
"""
import asyncio
import json
import subprocess
import sys
from collections import Counter

from openai import AsyncOpenAI

from agent_loop import answer, recall
from common import Tee, build_graphiti, load_conversation

RUNS = 10


async def child() -> None:
    question = load_conversation()["agent_session"]["turns"][0]
    graphiti = build_graphiti()
    memory = await recall(graphiti, question)       # naive: top 6
    await graphiti.close()
    print("MEMORY_JSON " + json.dumps(memory))


async def parent() -> None:
    say = Tee("07_repeatability.txt")
    question = load_conversation()["agent_session"]["turns"][0]
    seen: Counter = Counter()
    for _ in range(RUNS):
        out = subprocess.run([sys.executable, __file__, "child"],
                             capture_output=True, text=True, check=True)
        line = next(x for x in out.stdout.splitlines()
                    if x.startswith("MEMORY_JSON "))
        seen[json.loads(line[len("MEMORY_JSON "):])] += 1

    llm = AsyncOpenAI()
    say(f"question: {question}")
    say(f"{RUNS} fresh processes, same graph, top 6 facts")
    say(f"distinct results (as sets of facts): "
        f"{len({frozenset(m.splitlines()) for m in seen})}")
    say()
    for memory, count in seen.most_common():
        has_priya = "Priya Raman has been the CTO" in memory
        say(f"{count} of {RUNS} runs  |  Priya's fact retrieved: "
            f"{'yes' if has_priya else 'NO'}")
        for fact in memory.splitlines():
            say("  " + fact[:74])
        say("  ATLAS  " + await answer(llm, memory, question))
        say()
    say.save()


asyncio.run(child() if sys.argv[1:] == ["child"] else parent())
