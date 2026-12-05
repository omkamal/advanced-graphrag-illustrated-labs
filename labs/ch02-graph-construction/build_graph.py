"""Chapter 2 lab, first half: a schema-typed medical property graph.

Reads the six made-up trial summaries in data/, extracts triples through a
strict schema gate, and writes the typed graph into Neo4j.
"""
import os
from collections import Counter
from typing import Literal

from llama_index.core import (PropertyGraphIndex, Settings,
                              SimpleDirectoryReader)
from llama_index.core.indices.property_graph import SchemaLLMPathExtractor
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.openai import OpenAI

from token_meter import meter, report_tokens

# --- setup -----------------------------------------------------------------
Settings.callback_manager = meter                  # count tokens we spend
llm = OpenAI(model="gpt-4o-mini", temperature=0)   # key read from env
embed_model = OpenAIEmbedding(model="text-embedding-3-small")
documents = SimpleDirectoryReader("data").load_data()

# --- the schema gate -------------------------------------------------------
# labels are UPPER_CASE on purpose: see the Heads Up box in the chapter
entities = Literal["DRUG", "DISEASE", "TRIAL", "PHASE",
                   "OUTCOME", "ADVERSE_EVENT"]
relations = Literal["TREATS", "CAUSES", "TESTS", "HAS_PHASE", "MEASURES"]

# every legal (head type, relation, tail type) combination
validation_schema = [
    ("DRUG",  "TREATS",    "DISEASE"),
    ("DRUG",  "CAUSES",    "ADVERSE_EVENT"),
    ("TRIAL", "TESTS",     "DRUG"),
    ("TRIAL", "HAS_PHASE", "PHASE"),
    ("TRIAL", "MEASURES",  "OUTCOME"),
]

extractor = SchemaLLMPathExtractor(
    llm=llm,
    possible_entities=entities,
    possible_relations=relations,
    kg_validation_schema=validation_schema,
    strict=True,            # drop anything off-schema
)

# --- the store and the build -----------------------------------------------
graph_store = Neo4jPropertyGraphStore(
    username=os.environ.get("NEO4J_USER", "neo4j"),
    password=os.environ["NEO4J_PASSWORD"],
    url=os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
)
graph_store.structured_query("MATCH (n) DETACH DELETE n")  # start clean

index = PropertyGraphIndex.from_documents(
    documents,                        # the clinical-trial corpus
    kg_extractors=[extractor],        # the strict schema gate
    property_graph_store=graph_store, # write typed graph into Neo4j
    embed_model=embed_model,          # vectors alongside graph = mutual index
    use_async=False,                  # plain script: one event loop
)

# --- what did we build? ----------------------------------------------------
rows = graph_store.structured_query(
    "MATCH (s:__Entity__)-[r]->(t:__Entity__) "
    "RETURN labels(s) AS sl, s.name AS s, type(r) AS r, "
    "labels(t) AS tl, t.name AS t ORDER BY r, s, t"
)
kind = lambda labels: [x for x in labels if not x.startswith("__")][0]
print(f"documents: {len(documents)}   typed triples: {len(rows)}")
by_type = Counter(row["r"] for row in rows)
print("by relation:", ", ".join(f"{r} {n}" for r, n in sorted(by_type.items())))
for row in rows:
    print(f"  ({row['s']}:{kind(row['sl'])}) -[{row['r']}]-> "
          f"({row['t']}:{kind(row['tl'])})")
report_tokens()
