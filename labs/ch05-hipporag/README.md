# Chapter 5 lab: HippoRAG on three passages

Three small scripts for Chapter 5. They show the mechanism and the plumbing;
they are not a benchmark. On three passages almost any retriever returns the
right two, and the chapter says so.

| File | What it does | Output |
|---|---|---|
| `ppr_by_hand.py` | NumPy only. Personalized PageRank on a four-node graph (Stanford, Sudhof, Alzheimer's, California): specificity, reset vector, closed-form solve, hop-by-hop series, passage scores. Source of the chapter's "The Whole Recall, with Numbers". | `outputs/ppr_by_hand.txt` |
| `synonym_cosines.py` | Cosine similarity of five entity-name pairs with `text-embedding-3-small`, against the 0.8 synonymy threshold. Source of the worked numbers after the synonymy equation. | `outputs/synonym_cosines.txt` |
| `hippo_lab.py` | The chapter's lab listing: index three passages with the `hipporag` package, retrieve, answer. | `outputs/hippo_lab.txt` |
| `inspect_index.py` | Opens the index that `hippo_lab.py` saved: lists nodes, synonymy edges, and the recognition-memory filter's reply from the LLM cache. Run it after `hippo_lab.py`. | `outputs/inspect_index.txt` |

## Run it

```bash
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...        # read from the environment only
.venv/bin/python ppr_by_hand.py
.venv/bin/python synonym_cosines.py
.venv/bin/python hippo_lab.py     # writes the index under work/ (git-ignored)
.venv/bin/python inspect_index.py
```

The install is large (several gigabytes): `hipporag` 2.0.0a3 pins PyTorch and
vLLM even when only hosted models are called. No local model is loaded by
these scripts and no GPU is used.

## What was run

Run on 2026-12-04, Python 3.10.12.

- `hipporag` 2.0.0a3 from PyPI (MIT licence; repository
  https://github.com/OSU-NLP-Group/HippoRAG). This is HippoRAG 2. The
  version-one code is on the repository's `legacy` branch and was not run.
- Installed with it: `python-igraph` 0.11.8 (GPL-2.0-or-later), `openai`
  1.58.1 (Apache-2.0), `torch` 2.5.1 (BSD-3-Clause), `transformers` 4.45.2
  (Apache-2.0), `numpy` 1.26.4 (BSD-3-Clause).
- Models: `gpt-4o-mini` (entity recognition, triple extraction, triple
  filter, answer) and `text-embedding-3-small` (all embeddings). The authors
  use NV-Embed-v2, which needs a large GPU; we did not.

Measured tokens for one full run of `hippo_lab.py` (from the package's own
logs and the QA metadata): entity recognition 483 prompt + 46 completion;
triple extraction 1,399 + 101; triple filter 2,815 + 73; answer 715 + 68.
Total about 5,700 tokens, well under one US cent. `synonym_cosines.py` uses
15 embedding tokens.

The scripts were written for the book against the package's public API
(`HippoRAG(...)`, `index`, `retrieve`, `rag_qa`). No code was copied from the
repository.
