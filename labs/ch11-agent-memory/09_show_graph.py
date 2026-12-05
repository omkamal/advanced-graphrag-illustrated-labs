"""Print the stored graph at page width, with each fact's source turn.

No model is called: this only reads the embedded database.
Run after 01_graphiti_ingest.py:  .venv/bin/python 09_show_graph.py
Output: outputs/09_show_graph.txt
"""
import asyncio

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EpisodicNode

from common import GROUP, Tee, build_graphiti, day

say = Tee("09_show_graph.txt")


async def main() -> None:
    graphiti = build_graphiti()
    driver = graphiti.driver
    episodes = await EpisodicNode.get_by_group_ids(driver, [GROUP])
    edges = await EntityEdge.get_by_group_ids(driver, [GROUP])
    turn = {episode.uuid: episode.name for episode in episodes}
    edges.sort(key=lambda e: (e.valid_at is None, e.valid_at, e.fact))

    say(f"{'fact':<34}{'valid_at':<11}{'invalid_at':<11}"
        f"{'created_at':<11}{'expired_at':<10}")
    for e in edges:
        say(f"{e.fact[:32]:<34}{day(e.valid_at):<11}"
            f"{day(e.invalid_at):<11}{day(e.created_at):<11}"
            f"{day(e.expired_at):<10}")

    say()
    say("where each fact came from (episode names):")
    for e in edges:
        sources = ", ".join(sorted(turn.get(u, "?") for u in e.episodes))
        say(f"  {e.fact[:44]:<46}<- {sources}")
    say.save()
    await graphiti.close()


asyncio.run(main())
