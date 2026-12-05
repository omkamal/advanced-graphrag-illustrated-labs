"""Build community nodes on a copy of the lab graph and print them.

Run after 01_graphiti_ingest.py:  .venv/bin/python 08_graphiti_communities.py
Output: outputs/08_graphiti_communities.txt
"""
import asyncio
import shutil

import meter
from common import GROUP, WORK, Tee, build_graphiti

meter.install()
say = Tee("08_graphiti_communities.txt")


async def main() -> None:
    shutil.copy(WORK / "graphiti.db", WORK / "graphiti-communities.db")
    graphiti = build_graphiti("graphiti-communities.db")
    with meter.phase("communities"):
        nodes, edges = await graphiti.build_communities(group_ids=[GROUP])
    say(f"{len(nodes)} community nodes, {len(edges)} membership edges")
    for node in nodes:
        summary = " ".join(node.summary.split())
        say(f"  {node.name}: {summary[:150]}")
    say("  " + meter.line("communities"))
    say.save()
    await graphiti.close()


asyncio.run(main())
