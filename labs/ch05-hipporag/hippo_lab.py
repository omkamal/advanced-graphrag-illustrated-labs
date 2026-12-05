"""Chapter 5 lab: HippoRAG 2 (pip package `hipporag`) on three passages.

Needs OPENAI_API_KEY in the environment. Uses gpt-4o-mini for OpenIE,
triple filtering and answering, and text-embedding-3-small as the encoder,
so nothing is loaded on a local GPU.
"""
import shutil
from hipporag import HippoRAG

SAVE_DIR = "work/hippo_demo"
shutil.rmtree(SAVE_DIR, ignore_errors=True)      # start from a clean index

hipporag = HippoRAG(
    save_dir=SAVE_DIR,                           # where the index is stored
    llm_model_name="gpt-4o-mini",                # NEOCORTEX
    embedding_model_name="text-embedding-3-small",   # PHR
)

docs = [
    "Thomas Sudhof is a professor at Stanford University.",
    "Sudhof's lab studies the molecular basis of Alzheimer's disease.",
    "Stanford University is located in California.",
]

# OFFLINE: OpenIE triples -> entity + passage graph -> synonymy edges
hipporag.index(docs=docs)

queries = ["Which Stanford professor studies Alzheimer's?"]

# ONLINE: query -> triples -> filter -> seeds -> Personalized PageRank
retrieval_results = hipporag.retrieve(queries=queries, num_to_retrieve=2)

print("=== RETRIEVAL ===")
for r in retrieval_results:
    print(r.question)
    for doc, score in zip(r.docs, r.doc_scores):
        print(f"  {score:.4f}  {doc}")

# rag_qa returns a tuple: (solutions, raw LLM messages, metadata)
solutions, messages, metadata = hipporag.rag_qa(retrieval_results)

print("=== ANSWER ===")
for s in solutions:
    print(s.question, "->", s.answer)
print("=== QA METADATA ===")
print(metadata)

g = hipporag.graph                               # the igraph index
print("=== GRAPH ===")
print("nodes:", g.vcount(), "edges:", g.ecount())
