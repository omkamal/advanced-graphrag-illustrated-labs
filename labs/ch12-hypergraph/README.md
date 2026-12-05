# Chapter 12 lab — a hypergraph by hand, then HyperGraphRAG

Companion code for Chapter 12, *N-ary Facts and Hypergraph Retrieval:
HyperGraphRAG*. Every listing in the chapter is an excerpt from a script in
this folder, and every output block in the chapter is copied from `outputs/`
(long lines re-wrapped for the page).

## What is here

| File | What it does | Needs the API? |
|---|---|---|
| `01_triples_lose_the_fact.py` | Flattens facts into pairs and into triples, and shows what cannot be recovered | no |
| `02_hypergraph_as_bipartite.py` | Stores six n-ary facts as a bipartite graph in NetworkX; retrieval by entity and by hyperedge; cross-check with XGI | no |
| `03_build_hypergraphrag.py` | Builds the HyperGraphRAG index twice (gleaning off / library defaults) and prints every hyperedge | yes |
| `04_two_lane_retrieval.py` | Replays the paper's two-lane retrieval and expansion by hand on the index from step 3 | yes (embeddings + 1 small chat call) |
| `05_ask_and_compare.py` | Eight questions answered six ways (plain vector RAG, two triple baselines, hyperedges only, HyperGraphRAG lean and as shipped), with metered tokens | yes |
| `06_charts.py` | Draws the three matplotlib figures into `figures/ch12/` from the recorded numbers | no |
| `common.py` | OpenAI client helpers and the token meter | — |
| `data/corpus.json` | Six short fictional documents (290 words) | — |
| `data/questions.json` | Eight questions with the regular expressions used to score answers | — |
| `outputs/` | Captured output of every script, exactly as printed, plus `results.json` and `build_stats.json` | — |

## Library, version, licence

- **HyperGraphRAG** — <https://github.com/LHRLAB/HyperGraphRAG>, commit
  `e01d2f2a5f3d1e80415b933c10fa7d14587cf811` (2 November 2026), package
  version string `1.0.6`, **MIT licence** (© 2025 Haoran Luo). It is not
  published on PyPI and has no `setup.py`, so the lab imports it from a clone
  placed in `_upstream/` (git-ignored); see `common.use_upstream()`.
- NetworkX 3.7 (BSD-3-Clause) is the hand-built store; XGI 1.1 (BSD-3-Clause)
  is used only as a cross-check.
- Models: `gpt-4o-mini` (chat, temperature 0) and `text-embedding-3-small`,
  through the OpenAI API. The key is read from the `OPENAI_API_KEY`
  environment variable by the OpenAI client; it is never printed or stored.

## Install

Run from the repository root (these are the commands of Listing 12.4; they were
run from scratch on 4 December 2026, Python 3.12.3, Linux):

```bash
cd labs/ch12-hypergraph
uv venv .venv --python 3.12
git clone https://github.com/LHRLAB/HyperGraphRAG \
    _upstream/HyperGraphRAG
git -C _upstream/HyperGraphRAG checkout e01d2f2
uv pip install --python .venv/bin/python -r requirements.txt
```

`requirements.txt` pins what the lab's own scripts import, followed by the
packages named in HyperGraphRAG's own (unversioned) `requirements.txt` at the
versions that resolved on that day. The upstream list is heavy (it includes
`torch==2.3.0` and several database clients the lab never touches) because the
library imports them at module level; the virtual environment is about 5.6 GB.
On import you will see `transformers` print "Disabling PyTorch because PyTorch
>= 2.6 is required but found 2.3.0". That is harmless here: the lab uses only
the OpenAI path and no local model, and no GPU.

## Run

```bash
cd labs/ch12-hypergraph
.venv/bin/python 01_triples_lose_the_fact.py     # no API
.venv/bin/python 02_hypergraph_as_bipartite.py   # no API
export OPENAI_API_KEY=...                        # your own key
.venv/bin/python 03_build_hypergraphrag.py       # builds work/lean and work/shipped
.venv/bin/python 04_two_lane_retrieval.py        # needs work/lean from step 3
.venv/bin/python 05_ask_and_compare.py           # needs both indexes from step 3
.venv/bin/python 06_charts.py                    # no API; reads outputs/*.json
```

`work/` (the index files) and `hypergraphrag.log` (written by the library into
the current directory) are git-ignored. Scripts 1, 2 and 6 are deterministic.
Scripts 3 to 5 call an LLM: expect the hyperedge counts, the extracted triples
and therefore the scores to differ a little from run to run, even at
temperature 0. The files in `outputs/` are the single recorded run that the
chapter quotes; if you rerun step 3 or 5, your numbers replace them.

## What the recorded run measured (4 December 2026)

| | lean build (`entity_extract_max_gleaning=0`) | as shipped (gleaning on: up to 2 rounds, with a check between) |
|---|---|---|
| hyperedge / entity nodes / membership edges | 16 / 37 / 49 | 33 / 56 / 81 |
| hyperedges with a single member | 3 | 14 |
| LLM calls, prompt + completion tokens | 6, 22,880 + 2,585 | 18, 77,265 + 5,361 |
| embedding tokens | 2,126 | 3,120 |

| method | correct of 8 | LLM calls / question | query-analysis prompt tokens | answer prompt tokens | total |
|---|---|---|---|---|---|
| plain vector RAG, top-2 documents | 7 | 1 | 0 | 209 | 209 |
| binary triples, retrieved (k=5 per lane) | 3 | 1 | 0 | 249 | 249 |
| binary triples, whole graph | 3 | 1 | 0 | 741 | 741 |
| hyperedges only (lean, `top_k=5`) | 8 | 2 | 3,770 | 490 | 4,260 |
| HyperGraphRAG, lean, `top_k=5` | 8 | 2 | 3,770 | 1,526 | 5,296 |
| HyperGraphRAG as shipped, `top_k=60` | 8 | 2 | 3,770 | 4,301 | 8,070 |

Baseline index builds: vector, 413 embedding tokens; triples, 1,516 prompt +
656 completion tokens (42 triples). Per-question figures are means over the
eight questions as reported by the API.

**Read this before quoting the accuracy column.** Eight questions written by the
chapter's author, one run, one model. The triple baseline is a deliberately
minimal from-scratch extractor (one-line prompt, no edge descriptions, no
source chunks); it is not LightRAG or any production system. In an earlier
exploratory run the two triple conditions scored 4/8 and 5/8.

## Cost

The recorded run of scripts 3 to 5 used about 254,000 prompt tokens, 14,400
completion tokens and 5,200 embedding tokens: roughly **5 US cents** at the
list prices of 4 December 2026 (`gpt-4o-mini` $0.15 / $0.60 per million
input / output tokens, `text-embedding-3-small` $0.02 per million). Including
the exploratory runs made while writing the lab, the whole chapter cost an
estimated 15 to 20 cents.

## Notes on the library at this commit

Things that will save you time (details in `research-notes.md`):

- Only `QueryParam(mode="hybrid")`, the default, is implemented.
- Each query first runs the full extraction prompt on the question (about
  3,770 prompt tokens with `gpt-4o-mini`) before retrieving anything.
- The library caches LLM responses in the working directory by default; the
  lab reopens the indexes with `enable_llm_cache=False` so that every query is
  really made and metered.
- Retrieval ranking in the code is cosine similarity with a fixed 0.2 cut-off
  and one `top_k`; the similarity-times-score ranking and the thresholds of the
  paper are not in the code. Script 4 implements the paper's version by hand.
