"""Write three sessions into Graphiti, one episode per conversation turn.

Run:  .venv/bin/python 01_graphiti_ingest.py
Output: outputs/01_graphiti_ingest.txt, outputs/graphiti_write.json
"""
import asyncio
import json
import shutil

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode

import meter
from common import GROUP, OUT, WORK, Tee, build_graphiti, day
from common import load_conversation, when

meter.install()
say = Tee("01_graphiti_ingest.txt")


async def main() -> None:
    for old in WORK.glob("graphiti.db*"):       # start from an empty graph
        old.unlink() if old.is_file() else shutil.rmtree(old)
    convo = load_conversation()
    graphiti = build_graphiti()
    await graphiti.build_indices_and_constraints()

    with meter.phase("write"):
        for session in convo["sessions"]:
            for n, turn in enumerate(session["turns"], start=1):
                body = (f"{convo['user']}: {turn['user']}\n"
                        f"{convo['assistant']}: {turn['assistant']}")
                result = await graphiti.add_episode(
                    name=f"{session['id']}-turn{n}",
                    episode_body=body,
                    source=EpisodeType.message,
                    source_description="chat between Lena and Atlas",
                    reference_time=when(session["date"]),   # event clock
                    group_id=GROUP,
                )
                say(f"{session['label']:<9}{result.episode.name}: "
                    f"{len(result.nodes)} entities, "
                    f"{len(result.edges)} facts touched")

    driver = graphiti.driver
    episodes = await EpisodicNode.get_by_group_ids(driver, [GROUP])
    nodes = await EntityNode.get_by_group_ids(driver, [GROUP])
    edges = await EntityEdge.get_by_group_ids(driver, [GROUP])
    names = {node.uuid: node.name for node in nodes}

    say()
    say(f"graph: {len(episodes)} episodes, {len(nodes)} entity nodes, "
        f"{len(edges)} entity edges")
    say("entities: " + ", ".join(sorted(names.values())))
    say()
    say(f"{'fact':<58}{'valid_at':<12}{'invalid_at':<12}"
        f"{'created_at':<12}{'expired_at':<12}")
    edges.sort(key=lambda e: (e.valid_at is None, e.valid_at, e.fact))
    for e in edges:
        say(f"{e.fact[:56]:<58}{day(e.valid_at):<12}{day(e.invalid_at):<12}"
            f"{day(e.created_at):<12}{day(e.expired_at):<12}")

    say()
    say("tokens by Graphiti prompt (its own tracker):")
    usage = graphiti.token_tracker.get_usage()
    for name, u in sorted(usage.items()):
        say(f"  {name:<44}calls={u.call_count:<3}"
            f"in={u.total_input_tokens:<7}out={u.total_output_tokens}")
    say()
    say("tokens by phase (this lab's meter, includes embeddings):")
    say("  " + meter.line("write"))

    (OUT / "graphiti_write.json").write_text(json.dumps({
        "meter": meter.snapshot(),
        "episodes": len(episodes), "nodes": len(nodes), "edges": len(edges),
        "facts": [{
            "fact": e.fact, "name": e.name,
            "source": names.get(e.source_node_uuid),
            "target": names.get(e.target_node_uuid),
            "valid_at": day(e.valid_at), "invalid_at": day(e.invalid_at),
            "created_at": day(e.created_at), "expired_at": day(e.expired_at),
            "episodes": len(e.episodes),
        } for e in edges],
    }, indent=2))
    say.save()
    await graphiti.close()


asyncio.run(main())
