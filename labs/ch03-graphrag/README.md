# Chapter 3 lab: one index, three lenses (Microsoft GraphRAG)

Builds a GraphRAG index over nine short fictional news clippings about
"Northwind Pharma" and runs Global, Local and DRIFT search over it.

- Library: `graphrag` 3.3.0 (PyPI, released 2026-10-08), MIT licence,
  https://github.com/microsoft/graphrag
- Models: `gpt-4o-mini` (completion), `text-embedding-3-small` (embeddings)
- Vector store: LanceDB 0.38.0 (embedded, installed with graphrag)
- Python 3.12.3

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...            # never written to a file
bash 01-build-index.sh               # about one minute
GRAPHRAG_API_KEY=$OPENAI_API_KEY \
    .venv/bin/python 02_three_lenses.py > outputs/02-three-lenses.txt
```

`01-build-index.sh` deletes the `.env` file that `graphrag init` creates and
passes the key through the environment instead.

## Files

| File | What it is |
|---|---|
| `data/*.txt` | the nine clippings (617 words in all), written for the book |
| `01-build-index.sh` | `graphrag init`, one settings change (`max_cluster_size` 10 -> 6), `graphrag index` |
| `02_three_lenses.py` | Global, Local and DRIFT through the Python API, with a call and token meter |
| `outputs/settings.yaml` | the settings file the index was built with (no secrets) |
| `outputs/01-build-index.log` | console output of the build |
| `outputs/02-three-lenses.txt` | console output of the queries; every number in the chapter comes from this file |
| `work/` | the GraphRAG workspace (git-ignored) |

## Cost

Index build plus all queries: under 0.05 US dollars with `gpt-4o-mini`.
Query run recorded in `outputs/02-three-lenses.txt`: Global 5 LLM calls
(9,983 prompt + 1,850 completion tokens), Local 1 call (5,688 + 109),
DRIFT 9 calls (21,612 + 4,414).

LLM output varies from run to run. Entity counts, community sizes, scores
and answers will differ if you rebuild; the chapter quotes the run kept here.
Two lines of the output file are wider than 78 characters and are left out
of the book's excerpts.
