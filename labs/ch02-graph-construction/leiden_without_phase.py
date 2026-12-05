"""Side experiment: what if the trial phase were a property, not a node?

Projects the same graph without the PHASE hub nodes and reruns Leiden in
stream mode (nothing is written back to the database).
"""
import os

from neo4j import GraphDatabase

driver = GraphDatabase.driver(
    os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
    auth=(os.environ.get("NEO4J_USER", "neo4j"),
          os.environ["NEO4J_PASSWORD"]),
)
with driver.session() as session:
    session.run("CALL gds.graph.drop('noPhase', false)").consume()
    session.run(
        "MATCH (s:__Entity__)-[r]->(t:__Entity__) "
        "WHERE NOT s:PHASE AND NOT t:PHASE "
        "RETURN gds.graph.project('noPhase', s, t, {}, "
        "{ undirectedRelationshipTypes: ['*'] })"
    ).consume()
    stats = session.run(
        "CALL gds.leiden.stats('noPhase', {gamma: 1.0, randomSeed: 19}) "
        "YIELD communityCount, modularity "
        "RETURN communityCount, modularity"
    ).single()
    print(f"communityCount: {stats['communityCount']}   "
          f"modularity: {stats['modularity']:.3f}")
    rows = session.run(
        "CALL gds.leiden.stream('noPhase', {gamma: 1.0, randomSeed: 19}) "
        "YIELD nodeId, communityId "
        "RETURN communityId, collect(gds.util.asNode(nodeId).name) AS names "
        "ORDER BY communityId"
    )
    for row in rows:
        print(f"  community {row['communityId']}: "
              f"{', '.join(sorted(row['names']))}")
    session.run("CALL gds.graph.drop('noPhase', false)").consume()
driver.close()
