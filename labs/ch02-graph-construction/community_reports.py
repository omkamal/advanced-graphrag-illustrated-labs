"""Chapter 2 lab, finishing touch: one pre-written report per community."""
import json
import os

from llama_index.core import Settings
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.openai import OpenAI

from token_meter import meter, report_tokens

Settings.callback_manager = meter
llm = OpenAI(model="gpt-4o-mini", temperature=0)
graph_store = Neo4jPropertyGraphStore(
    username=os.environ.get("NEO4J_USER", "neo4j"),
    password=os.environ["NEO4J_PASSWORD"],
    url=os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
)


def group_by_community(store):
    """Yield (community id, member names) from the last Leiden level."""
    rows = store.structured_query(
        "MATCH (e:__Entity__) "
        "RETURN e.communityId[-1] AS community, collect(e.name) AS names "
        "ORDER BY community"
    )
    for row in rows:
        yield row["community"], row["names"]


def collect_source_chunks(store, names):
    """Follow MENTIONS links back from the entities to their chunks."""
    rows = store.structured_query(
        "MATCH (c:Chunk)-[:MENTIONS]->(e:__Entity__) "
        "WHERE e.name IN $names "
        "RETURN DISTINCT c.file_name AS source, c.text AS text "
        "ORDER BY source",
        param_map={"names": names},
    )
    return "\n".join(f"[{row['source']}] {row['text']}" for row in rows)


reports = {}

# group nodes by their Leiden communityId, then summarize each once
for community_id, nodes in group_by_community(graph_store):
    member_text = collect_source_chunks(graph_store, nodes)  # mutual index
    report = llm.complete(
        "Summarize this clinical-trial community in two sentences. "
        f"Use only the text below.\n{member_text}"
    )
    reports[community_id] = report.text       # the global summary map
    print(f"community {community_id} ({len(nodes)} entities)")
    print(f"  {report.text}")

with open("outputs/community_reports.json", "w") as f:
    json.dump(reports, f, indent=2)
report_tokens()
# index now = typed property graph + Leiden communities + reports
