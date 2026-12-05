# Chapter 6 lab: LinearRAG in miniature

One script, `linearrag_mini.py`, written for the book. It is **not** the
official implementation: it follows the method of the LinearRAG paper on five
two-sentence passages so that every intermediate number can be printed and
checked by hand. It shows the mechanism. It is not a benchmark, and on this
corpus plain dense retrieval finds the same top two passages.

| Step | What happens | LLM tokens |
|---|---|---|
| 1 | spaCy splits sentences and tags entities | 0 |
| 2 | mention matrix `M` (sentence x entity), contain matrix `C` (passage x entity), embeddings | 0 |
| 3 | Local Semantic Bridging: seeds from the question's entities, spread through sentences, prune | 0 |
| 4 | Personalized PageRank on the entity-passage graph with hybrid passage seeds | 0 |
| 5 | one `gpt-4o-mini` call to write the answer (skipped if `OPENAI_API_KEY` is unset) | 72 + 14 |

Output of the run that the chapter prints: `outputs/linearrag_mini.txt`.
Corpus: `data/passages.txt`, one passage per line.

## Run it (CPU)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
export HF_HOME=/path/to/model-cache         # optional: where the models are cached
export OPENAI_API_KEY=...                   # only for step 5
CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false \
    .venv/bin/python linearrag_mini.py
```

The first run downloads `en_core_web_trf` (about 460 MB) and
`all-mpnet-base-v2` (about 440 MB). A run takes under a minute on a laptop
CPU once the models are cached. Cost: one answer call, far below one US cent.

## What was run

Run on 2026-12-04, Python 3.12.3, CPU only.

- spaCy 3.8.18 (MIT) with `en_core_web_trf` 3.8.0 (MIT)
- sentence-transformers 6.3.0 (Apache-2.0) with `all-mpnet-base-v2`
  (Apache-2.0)
- NetworkX 3.7 (BSD-3-Clause), NumPy 2.5.5 (BSD-3-Clause)
- torch 2.15.0+cpu (BSD-3-Clause), transformers 5.26.0 (Apache-2.0)
- openai 3.63.0 (Apache-2.0), model `gpt-4o-mini`

## Relation to the official code

The official repository is https://github.com/DEEP-PolyU/LinearRAG (GPL-3.0).
Its README and `src/LinearRAG.py` were read on 2026-12-04 to check the method
and the default settings. It was **not** executed (it expects the benchmark
datasets in its own format), and no code was copied from it. Differences you
should know about are listed in `research-notes.md`.
