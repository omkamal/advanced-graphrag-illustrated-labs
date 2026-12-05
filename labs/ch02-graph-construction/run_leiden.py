"""Chapter 2 lab, second half: Leiden communities with Neo4j GDS.

Runs the two statements in leiden.cypher, then prints who landed where.
"""
import os
import re

from neo4j import GraphDatabase

driver = GraphDatabase.driver(
    os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
    auth=(os.environ.get("NEO4J_USER", "neo4j"),
          os.environ["NEO4J_PASSWORD"]),
)
source = re.sub(r"//.*", "", open("leiden.cypher").read())  # strip comments
project, leiden = [s.strip() for s in source.split(";") if s.strip()]

with driver.session() as session:
    session.run("CALL gds.graph.drop('clinicalGraph', false)").consume()
    session.run(project).consume()
    stats = session.run(leiden).single()
    print(f"communityCount: {stats['communityCount']}   "
          f"modularity: {stats['modularity']:.3f}   "
          f"ranLevels: {stats['ranLevels']}")
    members = session.run(
        "MATCH (e:__Entity__) "
        "RETURN e.communityId AS levels, collect(e.name) AS names "
        "ORDER BY levels"
    )
    for row in members:
        print(f"  levels {row['levels']}: {', '.join(sorted(row['names']))}")
driver.close()
