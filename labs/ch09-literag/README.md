# Chapter 9 lab: LiteRAG

Runs the official LiteRAG engine end to end on a 15-page invented wiki,
rebuilds each of its mechanisms from scratch, and measures tokens, latency
and cost against plain vector RAG and Microsoft GraphRAG's three search modes.

Paper: Coll Tejeda, Garcia Lopez, Barcelona-Pons, "LiteRAG: Cost-Efficient
Graph-Based Retrieval-Augmented Generation", arXiv:2609.10239v1 (9 Sep 2026).
Keep your own copy in `paper/` (git-ignored: the paper is the authors' work, CC BY 4.0 on arXiv, and is not redistributed here).

## Upstream software

| What | Value |
|---|---|
| Repository | https://github.com/CLOUDLAB-URV/LiteRAG |
| Licence | MIT |
| Commit | `90d8110f902a41ec6b78445041d498ea0a4aecd2` (16 Sep 2026) |
| Package | `literag` 1.0.0 (installed from the clone; not on PyPI under this name) |
| Index builder | Microsoft GraphRAG `graphrag==2.7.1` (MIT), the version the LiteRAG benchmark pins |
| DistComp D40 sample | shipped in the repository's `example-data/`; full dataset `macarronesc/DistComp` on Hugging Face (Apache-2.0, access request needed, not downloaded) |

Not to be confused with LightRAG (HKUDS, Chapter 4) or with the many unrelated
GitHub projects named "LiteRAG".

`miniliterag.py` is **the book's own reimplementation** of the paper's
Equations 1-8. It is not the official code and does not behave identically
(see `research-notes.md`, "Paper versus released code").

## Setup

```bash
cd labs/ch09-literag
git clone https://github.com/CLOUDLAB-URV/LiteRAG.git _upstream/LiteRAG
git -C _upstream/LiteRAG checkout 90d8110
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e _upstream/LiteRAG \
    openai tiktoken matplotlib
export OPENAI_API_KEY=...        # read from the environment only
bash 00_index_with_graphrag.sh   # optional: data/saffron_index is included
```

`_upstream/`, `work/` and `.venv/` are git-ignored. All scripts are run from
this directory with `.venv/bin/python <script>`; `08a_graphrag_baselines.py`
runs with `work/index-venv/bin/python`. Scripts 08 and 09 accept `--report` to
reprint their tables from the saved results of the last run without any API call.

## Scripts

| Script | What it shows | Captured output |
|---|---|---|
| `00_index_with_graphrag.sh` | builds the GraphRAG 2.7.1 index of `data/corpus/` | `data/saffron_index/` |
| `01_inspect_index.py` | (a) the index as a NetworkX graph; exports `data/saffron_graph.json`, `data/saffron_vectors.npz` | `outputs/01_inspect_index.txt` |
| `02_run_official_literag.py` | the official engine through LiteLLM and OpenAI, at paper thresholds and recalibrated | `outputs/02_run_official_literag.txt` |
| `miniliterag.py` | from-scratch Eq. 1-8 (module used by 03-08) | |
| `03_anchor_selection.py` | (b) three-signal anchor scores | `outputs/03_anchor_selection.txt` |
| `04_adaptive_threshold.py` | (c) the moving threshold on four questions | `outputs/04_adaptive_threshold.txt`, `.json` |
| `05_expansion.py` | (b) keep/prune decisions of the bounded BFS | `outputs/05_expansion.txt` |
| `06_hub_penalty.py` | (d) hub penalty values and a strength sweep | `outputs/06_hub_penalty.txt`, `.json` |
| `07_reasoning_chains.py` | (e) consensus ranking, chains, context sizes | `outputs/07_reasoning_chains.txt`, `07_context_sizes.json` |
| `08a_graphrag_baselines.py` | GraphRAG Local, Global, DRIFT on the same index | `outputs/08a_graphrag_baselines.json` |
| `08_compare_harness.py` + `compare_lib.py` | (f) seven pipelines, nine questions: calls, tokens, latency, cost, judge | `outputs/08_compare_harness.txt`, `08_results.json` |
| `09_distcomp40_eval.py` | the official engine on the authors' D40 sample (32 questions), re-embedded with OpenAI | `outputs/09_distcomp40_eval.txt`, `09_distcomp40.json` (measurements only; the answer texts go to the git-ignored `09_distcomp40_answers.json`) |
| `10_embedding_scale.py` | cosine scale of gemini-embedding-001 against text-embedding-3-small | `outputs/10_embedding_scale.txt`, `.json` |
| `11_charts.py` | draws the eight charts into `figures/ch09/` | |
| `diagnostics/` | two throwaway probes of the official engine cited in the notes | |

## Data

- `data/corpus/`: 15 pages (915 words) of the invented "Saffron Market"
  engineering wiki, written for this book.
- `data/questions.json`: nine questions with reference answers (q1 is the
  chapter's running question, q9 its "far end" variant).
- `data/saffron_index/`: GraphRAG output (parquet + LanceDB), 57 entities,
  80 relationships, 6 top-level communities.
- `data/query_cache.json`: cached query embeddings so scripts 03-07 rerun
  without API calls.

## Models and measured usage (4 December 2026)

Chat `gpt-4o-mini`, embeddings `text-embedding-3-small`, both through the
OpenAI API. Gemini, which the paper uses, was not used, so no number from the
paper is reproduced here.

| Step | Prompt tokens | Completion tokens | Approx. cost |
|---|---|---|---|
| GraphRAG index of 915 words (81 s) | 121,939 | 22,244 | $0.03 |
| GraphRAG Local + Global (9 q.) and DRIFT (3 q.) | 1,274,386 | 168,944 | $0.29 |
| Harness, four single-call pipelines, 9 q. (per run) | about 37,000 | about 2,000 | under $0.01 |
| DistComp D40, four pipelines, 32 q. (per run; judge calls extra) | 209,246 | 33,263 | $0.05 |

Total for the chapter including reruns, judge calls and experiments: about
0.6 US dollars (estimated from the token counts above at $0.15 / $0.60 per
million tokens; the OpenAI invoice was not consulted).
