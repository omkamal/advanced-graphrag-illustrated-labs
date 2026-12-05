# Chapter 7 lab: AGRAG's MCMI subgraph and StructRAG's pipeline, in miniature

Two scripts written for the book. Neither is the official implementation of
its paper. Each follows the paper's method on a corpus small enough that every
intermediate value can be printed and checked. They show mechanisms; they are
not benchmarks.

| File | What it does | Output |
|---|---|---|
| `agrag_mcmi_mini.py` | Part one. Ten supplier facts (`data/supplier_facts.txt`) become a graph. A question is mapped to its five nearest facts, one `gpt-4o-mini` call filters them, Personalized PageRank (damping 0.5) scores every node, each edge is priced at (1 - similarity) / 2, a Mehlhorn Steiner tree connects the terminals, and a greedy step adds edges while the ratio improves. | `outputs/agrag_mcmi_mini.txt` |
| `structrag_mini.py` | Part two. Five short company reports (`data/reports/`). A zero-shot router prompt picks a structure, a structurizer prompt rebuilds each report into it, a utilizer prompt decomposes the question and answers from the structure. A one-call baseline answers from the raw text for comparison. | `outputs/structrag_mini.txt` |

Two earlier outputs are kept as evidence of what did not work first time:

- `outputs/agrag_mcmi_mini_strict_rule.txt`: the greedy step scored every
  candidate edge by cost / influence of the one new endpoint. The edge that
  closes the cycle then scores 0.34 against a tree ratio of 0.29 and is
  rejected, so the result is the bare Steiner tree.
- `outputs/structrag_mini_first_run.txt`: the structurizer dropped the
  company names from its tables and the answer came back as "the fourth
  company". The fix was one sentence in the structurizer prompt.

## Run it

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...        # read from the environment only
.venv/bin/python agrag_mcmi_mini.py
.venv/bin/python structrag_mini.py
```

## What was run

Run on 2026-12-04, Python 3.12.3. No GPU, no local model.

- NetworkX 3.7 (BSD-3-Clause): `steiner_tree(..., method="mehlhorn")` and
  `pagerank(..., personalization=...)`; SciPy 1.18.1 (BSD-3-Clause) is needed
  by `pagerank`
- NumPy 2.5.5 (BSD-3-Clause)
- openai 3.63.0 (Apache-2.0); models `text-embedding-3-small` and
  `gpt-4o-mini`

Measured tokens:

- `agrag_mcmi_mini.py`: 97 embedding tokens, one filter call of 103 prompt +
  7 completion tokens.
- `structrag_mini.py`: 11 calls, 3,351 prompt + 1,447 completion tokens. The
  one-call baseline: 484 + 40.

Both together cost well under one US cent. LLM output varies between runs;
the chapter prints the run saved in `outputs/`.

## Relation to the official code

- AGRAG: https://github.com/Wyb0627/AGRAG. README read on 2026-12-04; not
  executed (the paper's setup serves a 14-billion-parameter model on an
  80 GB GPU). No code copied.
- StructRAG: the authors' repository was not executed either; the paper's
  router is a fine-tuned 7B model that we replace with a prompt.

Differences between our miniatures and the papers are listed in
`research-notes.md`.
