# Chapter 8 lab: a lazy graph index and a budget of relevance tests

Builds a LazyGraphRAG-style index over 48 short fictional news articles
(the "Port Alder Courier") with no language-model call, answers one broad
question under a relevance test budget, and compares the bill with the
eager index of the official `graphrag` package.

## Which implementation is which (read this first)

Microsoft has not released LazyGraphRAG as open source under that name
(see `research-notes.md`, section 2, for the dated record). The lab
therefore has three parts:

| Part | What it is | Whose code |
|---|---|---|
| `lazy_itk.py`, scripts `01` to `03`, `06`, `07` | `itk-query` 0.1.0, the "Query Text Data" engine of Microsoft's Intelligence Toolkit. Same mechanism as the LazyGraphRAG blog post; Microsoft never calls it LazyGraphRAG. | Microsoft, MIT licence |
| `lazy_mini.py` | A from-scratch teaching version (about 300 lines) that follows the blog post's table, with subqueries and claims. | Written for this book |
| `04_*` | `graphrag` 3.3.0, standard and fast indexing plus global and local search: the eager baseline. | Microsoft, MIT licence |

- Library: `itk-query` 0.1.0 and `itk-core` 0.1.0 from
  https://github.com/microsoft/intelligence-toolkit at commit
  `511200b0c76b4656d93757b139c03db48bd5a03e` (not on PyPI)
- Baseline: `graphrag` 3.3.0 (PyPI, released 2026-10-08)
- Models: `gpt-4o-mini` (chat), `text-embedding-3-small` (embeddings)
- Python 3.12.3; all runs made on 2026-12-04

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p .venv/nltk_data
.venv/bin/python -m nltk.downloader -d .venv/nltk_data \
    brown punkt punkt_tab
export OPENAI_API_KEY=...            # read from the environment only

.venv/bin/python 01_build_index.py        # index statistics, 0 chat tokens
.venv/bin/python 02_query.py 16           # one question, budget 16, trace
.venv/bin/python 03_budget_sweep.py       # 5 budgets x 5 runs (25 queries)
.venv/bin/python 06_refinement_effect.py  # two fixed refined queries
.venv/bin/python 07_community_ranking.py  # community promise scores
.venv/bin/python lazy_mini.py 24          # the from-scratch version
.venv/bin/python 05_charts.py             # the four charts (needs 03, 04)
```

Install `itk-core` and `itk-query` together, with the one command above.
PyPI has an unrelated package that is also called `itk-core` (medical
imaging); installing `itk-query` alone may fetch that one.

The noun-phrase extractor (TextBlob) needs the three NLTK data sets above.
`common.py` points `NLTK_DATA` at `.venv/nltk_data` unless you set it.

The eager baseline needs its own environment, because `graphrag` pins
newer versions of numpy, pandas and openai than the toolkit accepts:

```bash
uv venv work/venv --python 3.12
uv pip install --python work/venv/bin/python -r requirements-eager.txt
bash 04_eager_baseline.sh > outputs/04_eager_baseline.txt
```

`04_eager_baseline.sh` deletes the `.env` file that `graphrag init`
creates and passes the key through the environment instead. No script
prints the key or writes it to a file.

## Files

| File | What it is |
|---|---|
| `data/port_alder_courier.jsonl` | 48 articles (3,194 words) written for the book; 8 subjects, 6 articles each; `relevant` marks the 20 that help answer the running question (never shown to a model) |
| `common.py` | paths, model names, list prices, the token meter, output wrapping |
| `lazy_itk.py` | `build_index` and `lazy_answer`, the two functions printed in the chapter |
| `01_build_index.py` | builds the index and prints graph statistics and the index bill |
| `02_query.py` | one query with a full trace of the relevance tests |
| `03_budget_sweep.py` | budgets 4, 8, 16, 32, 48, five runs each; writes `outputs/budget_sweep.json` |
| `04_eager_baseline.sh`, `04_prepare_eager.py`, `04_collect_eager.py` | the `graphrag` baseline and its token collector |
| `05_charts.py` | the four measured charts in `figures/ch08/` |
| `06_refinement_effect.py` | same search, two refined queries that differ in two words |
| `07_community_ranking.py` | the promise score of each top-level community (no chat call) |
| `lazy_mini.py` | the teaching version; its `match()` is printed in the chapter |
| `outputs/` | the console output of every script, as printed; every number in the chapter comes from these files |
| `research-notes.md` | sources, the availability timeline, why this library |
| `work/`, `.cache/`, `.venv/` | workspaces, embedding cache, environment (git-ignored) |

## What was measured

All on 48 articles, `gpt-4o-mini`, 2026-12-04. Costs use OpenAI list
prices read that day: 0.15 and 0.60 US dollars per million input and
output tokens for `gpt-4o-mini`, 0.02 per million for the embeddings.

Index (before any question):

| Index | Chat calls | Chat tokens | Embedding tokens | Cost | Seconds |
|---|---|---|---|---|---|
| lazy (`itk-query`) | 0 | 0 | 5,395 | $0.000108 | 5.4 |
| `graphrag --method fast` | 15 | 46,338 | 14,165 | $0.0128 | 43.8 |
| `graphrag --method standard` | 194 | 372,213 | 35,349 | $0.0839 | 88.8 |

One lazy query, by budget (medians of five runs; "found" counts the 20
labelled articles that passed a relevance test; "vector" is the number of
labelled articles among the same number of top chunks by embedding only):

| Budget | Tests run | Found (range) | Vector | Chat tokens | Cost | Seconds |
|---|---|---|---|---|---|---|
| 4 | 4 | 4 (4-4) | 4 | 4,390 | $0.0011 | 13.1 |
| 8 | 8 | 6 (6-8) | 8 | 6,329 | $0.0015 | 15.2 |
| 16 | 16 | 9 (9-11) | 16 | 9,244 | $0.0019 | 19.4 |
| 32 | 32 | 17 (17-19) | 20 | 15,268 | $0.0029 | 26.9 |
| 48 | 38 | 20 (17-20) | 20 | 17,183 | $0.0032 | 28.4 |

Eager queries on the standard index: global search, 3 chat calls, 24,955
tokens counted on 2 of them, at least $0.0041, 17.6 s; local search, 1
call, tokens not reported, 11.1 s.

Teaching version at budget 24: 13 of 20 found, 35 chat calls, $0.0022,
45.2 s.

## Things to know before you trust the numbers

- `graphrag` 3.3.0 streams the last call of every query and reports no
  token usage for streamed calls. The global-search cost is a lower
  bound and the local-search cost is unknown.
- On this small, tidy corpus plain embedding ranking puts all 20 relevant
  articles in its first 20 positions. The lab does not show the lazy
  search retrieving better than vector search, and the chapter says so.
- The refined query changes from run to run and changes which chunks
  pass the relevance tests; see `outputs/06_refinement_effect.txt`.
  `outputs/02_query_budget16.txt` is the run traced in the chapter;
  `outputs/02_query_budget16_run2.txt` is a later run of the same
  command, in which the refined query named "strike action".
- LLM output varies. Graph statistics and token counts for the index
  repeat exactly; query traces, answers and seconds will differ a little.

## Cost

Everything, including runs thrown away while the scripts were written:
about 0.50 US dollars. One pass through the scripts as they stand: about
0.17 dollars, of which the `graphrag` baseline is about 0.10.
