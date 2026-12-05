"""Run the agent loop of agent_loop.py for one short session.

Run after 01_graphiti_ingest.py:
    .venv/bin/python 03_graphiti_agent.py naive      # the plain loop
    .venv/bin/python 03_graphiti_agent.py careful    # with two small fixes
Each run works on a fresh copy of the graph, so 01 and 02 stay repeatable.
Output: outputs/03_graphiti_agent_<mode>.txt
"""
import asyncio
import shutil
import sys

from openai import AsyncOpenAI

import meter
from agent_loop import answer, recall, remember
from common import WORK, Tee, build_graphiti, load_conversation, when

MODE = sys.argv[1] if len(sys.argv) > 1 else "naive"
CAREFUL = MODE == "careful"
meter.install()
say = Tee(f"03_graphiti_agent_{MODE}.txt")


async def main() -> None:
    shutil.copy(WORK / "graphiti.db", WORK / "graphiti-agent.db")
    session = load_conversation()["agent_session"]
    graphiti = build_graphiti("graphiti-agent.db")
    llm = AsyncOpenAI()

    for n, text in enumerate(session["turns"], start=1):
        with meter.phase("recall"):
            memory = await recall(graphiti, text, CAREFUL)
        with meter.phase("answer"):
            reply = await answer(llm, memory, text)
        with meter.phase("remember"):
            await remember(graphiti, f"agent-turn{n}", text, reply,
                           when(session["date"]), CAREFUL)
        say(f"LENA   {text}")
        say("MEMORY")
        say(memory)
        say(f"ATLAS  {reply}")
        say()

    say("tokens per phase, three turns (this lab's meter):")
    for name in ("recall", "answer", "remember"):
        say("  " + meter.line(name))
    say.save()
    await graphiti.close()


asyncio.run(main())
