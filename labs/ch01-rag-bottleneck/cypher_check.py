"""Runs the chapter's Cypher taste (query.cypher) on a real Neo4j.

Optional: needs a running Neo4j (the Chapter 2 lab explains how to start
one). Creates the three-node running example, runs the query, cleans up.
"""
import os

from neo4j import GraphDatabase

driver = GraphDatabase.driver(
    os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
    auth=(os.environ.get("NEO4J_USER", "neo4j"),
          os.environ["NEO4J_PASSWORD"]),
)
with driver.session() as session:
    session.run(
        "CREATE (:Executive {name: 'CFO'})-[:owns]->"
        "(:FinancialMetric {name: 'Mac revenue'})-[:affected_by]->"
        "(:MarketCondition {name: 'component supply'})"
    ).consume()
    for row in session.run(open("query.cypher").read()):
        print(row["e"]["name"], "->", row["m"]["name"])
    session.run(
        "MATCH (n) WHERE n:Executive OR n:FinancialMetric "
        "OR n:MarketCondition DETACH DELETE n"
    ).consume()
driver.close()
