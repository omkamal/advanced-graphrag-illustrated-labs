# Chapter 1 lab: the RAG bottleneck on nine sentences

A toy experiment for Chapter 1. It is a demonstration of a mechanism, not a
benchmark: the corpus was written to show how similarity search ranks
look-alike sentences above the sentence that holds the answer.

| File | What it does | Output |
|---|---|---|
| `vector_vs_graph.py` | Part 1: embeds nine one-sentence chunks and a multi-hop question, ranks by cosine similarity. Part 2: answers the same question by walking a three-node NetworkX graph. | `outputs/vector_vs_graph.txt` |
| `worked_examples.py` | Checks the hand-worked numbers in the chapter (the 2-D cosine example, 0.8^3 and 0.8^5). | `outputs/worked_examples.txt` |
| `query.cypher`, `cypher_check.py` | Optional. Runs the chapter's "tiny taste of Cypher" on a real Neo4j (the Chapter 2 lab explains how to start one). | `outputs/cypher_check.txt` |

## Run it

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...        # read from the environment only
.venv/bin/python worked_examples.py
.venv/bin/python vector_vs_graph.py
```

Embedding model: OpenAI `text-embedding-3-small` (ten short calls, far below
one US cent). No chat model is used. Scores can move in the third decimal
between runs of the embedding API.

Libraries: openai 3.63.0 (Apache-2.0), numpy 2.5.5 (BSD-3-Clause), networkx 3.7
(BSD-3-Clause), neo4j driver 5.28.8 (Apache-2.0, optional).
`cypher_check.py` was run against Neo4j Community 2026.10.2.
