# Advanced GraphRAG Illustrated: the labs

Code for the book *Advanced GraphRAG Illustrated* (second edition) by
Omar Kamal Hosney. One small lab per chapter, thirteen in all: each one runs a
graph-based retrieval method on a corpus small enough to read in a minute, and
keeps the output exactly as the scripts printed it, so you can compare your
run with the one the book quotes.

| Chapters | What the labs cover |
|---|---|
| 1 to 2 | Why similarity search misses multi-hop questions; building a property graph with a schema, communities and reports |
| 3 to 7 | Microsoft GraphRAG, LightRAG, HippoRAG, LinearRAG, AGRAG and StructRAG |
| 8 to 9 | LazyGraphRAG and LiteRAG: paying less for the index |
| 10 to 11 | Temporal knowledge graphs and agent memory (Graphiti, Mem0) |
| 12 | Hypergraphs (HyperGraphRAG) |
| 13 | Three routes, a router and a bill: a Text-to-Cypher agent against a vector index and a whole-corpus sweep |

## Where to start

[`labs/README.md`](labs/README.md) has the common setup and an index of every
lab with its libraries, their versions and licences, whether it needs an API
key, and what a full run cost. Each lab folder then has its own `README.md`.

In short:

```bash
cd labs/ch04-lightrag
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...        # read from the environment only
```

## Good to know

- **Cost.** Most labs call the OpenAI API with a small model on a tiny corpus.
  The recorded runs cost between a fraction of a US cent and about 60 US cents
  per lab. Several scripts need no key at all; the index says which.
- **No Docker.** Stores that need a server elsewhere run embedded here, or
  from a local tarball (Neo4j, chapter 2).
- **Recorded output.** `outputs/` in each lab holds what the scripts printed
  on the author's runs of December 2026. Model answers vary from run to run;
  counts of tokens and the shape of the results should be close.
- **Charts.** The chart scripts write PNG files to `figures/chNN/` at the root
  of this repository and create the folder if it is missing.
- **Upstream code is not included.** Where a lab uses a library that is not on
  PyPI, its README gives the repository and the commit to clone into
  `_upstream/`, which is git-ignored. Papers are not redistributed either.
- **Small demonstrations, not benchmarks.** The corpora are invented (a
  grocer's wiki, a town newspaper, a logistics firm's contracts) and far too
  small to rank one method above another.

## The video course

Chapters 1 to 7 and 13 follow a free video course by the same author:
<https://www.youtube.com/playlist?list=PLRuVe7tBSyC84B1OiCQL8FnnnZII0PIUZ>
