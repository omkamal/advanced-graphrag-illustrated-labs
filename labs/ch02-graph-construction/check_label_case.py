"""Check: do mixed-case entity labels survive the strict schema gate?

Runs the extractor (no database needed) on one document, twice: once with
mixed-case labels such as "Drug" (a natural first choice), once with
the upper-case labels the lab uses.
"""
from typing import Literal

from llama_index.core import SimpleDirectoryReader
from llama_index.core.graph_stores.types import KG_RELATIONS_KEY
from llama_index.core.indices.property_graph import SchemaLLMPathExtractor
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI

docs = SimpleDirectoryReader(input_files=["data/heart-1.txt"]).load_data()

mixed = dict(
    possible_entities=Literal["Drug", "Disease", "Trial", "Outcome",
                              "AdverseEvent"],
    possible_relations=Literal["TREATS", "HAS_PHASE", "MEASURES", "CAUSES"],
    kg_validation_schema={
        "Drug": ["TREATS", "CAUSES"],
        "Trial": ["HAS_PHASE", "MEASURES"],
        "Disease": ["CAUSES"],
    },
)
upper = dict(
    possible_entities=Literal["DRUG", "DISEASE", "TRIAL", "PHASE",
                              "OUTCOME", "ADVERSE_EVENT"],
    possible_relations=Literal["TREATS", "CAUSES", "TESTS", "HAS_PHASE",
                               "MEASURES"],
    kg_validation_schema=[
        ("DRUG", "TREATS", "DISEASE"),
        ("DRUG", "CAUSES", "ADVERSE_EVENT"),
        ("TRIAL", "TESTS", "DRUG"),
        ("TRIAL", "HAS_PHASE", "PHASE"),
        ("TRIAL", "MEASURES", "OUTCOME"),
    ],
)

for name, schema in [("mixed-case labels", mixed),
                     ("upper-case labels", upper)]:
    llm = OpenAI(model="gpt-4o-mini", temperature=0)  # fresh client per run
    extractor = SchemaLLMPathExtractor(llm=llm, strict=True, **schema)
    nodes = extractor(SentenceSplitter().get_nodes_from_documents(docs))
    kept = sum(len(n.metadata.get(KG_RELATIONS_KEY, [])) for n in nodes)
    print(f"{name}: {kept} triples survive the strict gate")
