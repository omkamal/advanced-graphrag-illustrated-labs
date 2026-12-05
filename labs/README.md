# Labs

One folder per chapter. Each lab has its own `README.md` (what it shows, how
to run it, what it cost), a pinned `requirements.txt`, and an `outputs/`
folder with the text exactly as the scripts printed it. (Some READMEs point to
a `research-notes.md`: the author's working notes on the sources read. They
are kept with the book's manuscript and are not part of the public code
repository; the sources themselves are in the book's bibliography.) This index is taken from those READMEs; where it and a
lab's README differ, the lab's README is right.

The labs are small demonstrations of mechanisms. None is a benchmark.

## Common setup

- **Python 3.12** and [`uv`](https://docs.astral.sh/uv/). Chapter 5 uses
  Python 3.10 (required by `hipporag`).
- One virtual environment per lab, inside the lab folder:

  ```bash
  cd labs/ch04-lightrag
  uv venv .venv --python 3.12
  uv pip install --python .venv/bin/python -r requirements.txt
  ```

- **`OPENAI_API_KEY` from the environment.** Every lab reads the key from the
  environment only and never writes it to a file:

  ```bash
  export OPENAI_API_KEY=...
  ```

- **No Docker.** Chapter 2 runs Neo4j Community from a local tarball with the
  GDS and APOC plugin jars (needs OpenJDK 21). Chapters 10, 11 and 13 use
  embedded stores (FalkorDBLite, Qdrant, Kuzu) that start inside the Python
  process.
- `.venv/`, `work/`, `_upstream/` and `.cache/` inside a lab are git-ignored.
  Upstream repositories are cloned into `_upstream/` and are not part of this
  repository.

Extra steps in some labs (details in each README):

| Lab | Extra step |
|---|---|
| ch02 | Download Neo4j Community 2026.10.2, the GDS jar and the APOC core jar into `work/`. |
| ch06 | Downloads the spaCy model `en_core_web_trf` (about 460 MB) and the embedding model `all-mpnet-base-v2` (about 440 MB); installs the CPU build of torch. |
| ch08 | Downloads NLTK data (brown, punkt, punkt_tab) and `en_core_web_sm`. A second environment `work/venv` (`requirements-eager.txt`) runs the `graphrag` baseline. |
| ch09 | Clone LiteRAG at the pinned commit into `_upstream/LiteRAG`. A second environment `work/index-venv` (graphrag 2.7.1, pyarrow 19.0.1) builds the index; a prebuilt index is in `data/saffron_index`. |
| ch11 | A second environment `work/venv-classic` (`requirements-classic.txt`) runs Mem0 1.0.11 with its graph store. |
| ch12 | Clone HyperGraphRAG at the pinned commit into `_upstream/HyperGraphRAG` (it is not on PyPI). |

## Index

Costs are the approximate OpenAI charges recorded in each lab's README for
the runs of 4 December 2026. Check current prices before you run.

| Ch. | Folder | What it shows | Main libraries (version, licence) | API key | Cost of a full run |
|---|---|---|---|---|---|
| 1 | `ch01-rag-bottleneck` | On nine sentences, similarity search ranks look-alike sentences above the one that holds the answer; a small graph finds it. | openai 3.63.0 (Apache-2.0), numpy 2.5.5 (BSD-3-Clause), networkx 3.7 (BSD-3-Clause), neo4j driver 5.28.8 (Apache-2.0, optional) | Yes (embeddings only). `worked_examples.py` needs none. | Far below 1 US cent |
| 2 | `ch02-graph-construction` | A medical property graph end to end: schema-typed extraction with LlamaIndex into Neo4j, Leiden communities with Neo4j GDS, one model-written report per community. | llama-index-core 0.14.26 (MIT), llama-index-graph-stores-neo4j 0.9.0 (MIT), Neo4j Community 2026.10.2 (GPL-3.0), Neo4j GDS 2026.10.2 (community licence) | Yes. `check_label_case.py` and `modularity_toy.py` need none. | Well under 5 US cents |
| 3 | `ch03-graphrag` | One Microsoft GraphRAG index over nine fictional news clippings, read with Global, Local and DRIFT search. | graphrag 3.3.0 (MIT) | Yes | Under 5 US cents |
| 4 | `ch04-lightrag` | A news chatbot's life cycle on five fictional articles: build, ask, insert breaking news, ask again, delete one article, ask a third time. | lightrag-hku 1.5.8 (MIT) | Yes | Under 1 US cent per run |
| 5 | `ch05-hipporag` | HippoRAG on three passages: the plumbing, and Personalized PageRank worked by hand. Python 3.10. | hipporag 2.0.0a3 (MIT), python-igraph 0.11.8 (GPL-2.0-or-later), openai 1.58.1 (Apache-2.0), torch 2.5.1 (BSD-3-Clause), transformers 4.45.2 (Apache-2.0) | Yes. `ppr_by_hand.py` needs none. | Well under 1 US cent |
| 6 | `ch06-linearrag` | LinearRAG in miniature, written for the book (not the official implementation): entities, sentences and passages with no relation extraction, every intermediate number printed. | spaCy 3.8.18 (MIT), sentence-transformers 6.3.0 (Apache-2.0), networkx 3.7 (BSD-3-Clause), numpy 2.5.5 (BSD-3-Clause), torch 2.15.0 CPU (BSD-3-Clause), openai 3.63.0 (Apache-2.0) | Only for the last step; steps 1 to 4 need none. | Far below 1 US cent |
| 7 | `ch07-agrag-structrag` | AGRAG's MCMI subgraph and StructRAG's pipeline in miniature, written for the book (neither is the official implementation). | networkx 3.7 (BSD-3-Clause), scipy 1.18.1 (BSD-3-Clause), numpy 2.5.5 (BSD-3-Clause), openai 3.63.0 (Apache-2.0) | Yes | Well under 1 US cent |
| 8 | `ch08-lazygraphrag` | A LazyGraphRAG-style index over 48 fictional news articles built with no model call, one broad question answered under a budget of relevance tests, and the bill compared with the eager `graphrag` index. | itk-core and itk-query 0.1.0 from Microsoft's Intelligence Toolkit at commit `511200b` (MIT), graphrag 3.3.0 (MIT) for the baseline | Yes | About 17 US cents for one pass (about 10 of them for the graphrag baseline); about 50 US cents for all recorded runs |
| 9 | `ch09-literag` | The official LiteRAG engine on a 15-page invented wiki, each mechanism rebuilt from scratch, and tokens, latency and cost measured against plain vector RAG and GraphRAG's three search modes; also a run on the authors' 40-document sample. | literag 1.0.0 from `CLOUDLAB-URV/LiteRAG` at commit `90d8110` (MIT), graphrag 2.7.1 (MIT) for the index | Yes | About 60 US cents in total |
| 10 | `ch10-temporal-graphs` | Facts that change: a bitemporal store written by hand, then the same story in Graphiti. | graphiti-core 0.32.1 (Apache-2.0), falkordblite 0.13.0 (see its repository: it bundles Redis and the FalkorDB module, each under its own licence), openai 3.63.0 (Apache-2.0), matplotlib 3.11.2 (BSD-style) | Part (b) only; part (a) needs none. | About 0.2 US cents for the recorded run; under 1 US dollar for the whole chapter's runs |
| 11 | `ch11-agent-memory` | One conversation in three sessions put into Graphiti and Mem0, and the same five questions asked of each. | graphiti-core 0.32.1 (Apache-2.0), mem0ai 2.2.1 and 1.0.11 (Apache-2.0), falkordblite 0.13.0 | Yes | About 15 US cents over all development runs |
| 12 | `ch12-hypergraph` | A hypergraph built by hand, then the HyperGraphRAG library on six fictional documents and eight questions. | HyperGraphRAG from `LHRLAB/HyperGraphRAG` at commit `e01d2f2` (MIT), xgi 1.1, networkx 3.7, openai 3.63.0 | Scripts 03 to 05; scripts 01, 02 and 06 need none. | About 5 US cents for the recorded run; 15 to 20 US cents for the chapter |
| 13 | `ch13-production` | Three ways to answer twelve questions about 24 generated supplier contracts (a vector index, a Text-to-Cypher agent that repairs its own queries, and a whole-corpus sweep), a router that picks one per question, and score, tokens, seconds and dollars for each. | llama-index-workflows 2.26.1 (MIT), falkordblite 0.13.0 (see its repository), openai 3.63.0 (Apache-2.0), numpy 2.5.5 (BSD-3-Clause), matplotlib 3.11.2 (BSD-style) | Yes. `make_corpus.py` and `make_charts.py` need none. | See the lab's README |

Licences are as stated in each lab's README, which also names the upstream
repository and commit where a library is installed from git, and says where a
file follows a third-party template.
