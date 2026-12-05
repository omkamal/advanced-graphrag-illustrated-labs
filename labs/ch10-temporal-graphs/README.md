# Chapter 10 lab: facts that change

Two parts, one story. Dana Reyes is CTO of Meridian Labs from 6 January 2025.
The wiki is indexed on 10 February 2026. On 16 March 2026 she moves to Helio
Systems and Priya Raman succeeds her. The assistant is asked on 3 April and
only reads the announcement on 8 July.

- **Part (a)** builds a bitemporal edge store in plain Python (standard
  library only, no LLM, no database) and runs the story on it.
- **Part (b)** gives the same story, as three dated paragraphs, to Graphiti
  on an embedded FalkorDB, with OpenAI models for extraction and embeddings.

Every listing in Chapter 10 of the book is copied from these files, and
every output block in the chapter is copied from `outputs/`.

## Files

| File | What it is |
|---|---|
| `bitemporal_store.py` | Part (a). The edge with four fields, the half-open test, `add_fact` (closes a contradicted edge, never deletes), `retract`, `correct`, `as_of`, `as_believed`. 119 lines. Listings 10.1 to 10.3. |
| `story_part_a.py` | The Dana story on the plain store, then four questions. Listing 10.4. |
| `other_changes.py` | Correction, silent retraction, advance notice, announced retraction. Listing 10.5. |
| `test_store.py` | Five checks, including out-of-order arrival and write-order independence. |
| `graphiti_story.py` | Part (b). Ingests `data/episodes.json`, prints every edge with its four timestamps, runs as-of and replay queries, records token usage. Listings 10.6 to 10.8. |
| `repeat_check.py` | Runs the whole Graphiti story N times on fresh graphs and reports how often the old edge was closed. |
| `make_chart.py` | Draws `figures/ch10/fig-10-15-write-path-tokens.png` from `outputs/token_usage.json`. |
| `data/episodes.json` | The three episodes used in the chapter. The March episode never says Dana left. |
| `data/episodes_explicit.json` | Same story; the March episode says Dana "left" and Priya "succeeded her". |

## Setup

Part (a) needs Python 3.10 or newer and nothing else.

Part (b) needs Python 3.12 or newer (a requirement of `falkordblite`) and an
OpenAI API key. No Docker and no database server: FalkorDBLite runs the
FalkorDB engine inside the Python process and keeps the graph in
`.falkordb/` (git-ignored).

```bash
cd labs/ch10-temporal-graphs
uv venv --python 3.12 .venv            # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...              # read from the environment only
```

## Run

```bash
python story_part_a.py        # -> outputs/part_a_story.txt
python other_changes.py       # -> outputs/part_a_other_changes.txt
python test_store.py          # -> outputs/part_a_tests.txt

.venv/bin/python graphiti_story.py            # -> outputs/part_b_graphiti.txt
.venv/bin/python repeat_check.py 8            # original wording
.venv/bin/python repeat_check.py 8 data/episodes_explicit.json
CH10_LLM_MODEL=gpt-6-sol .venv/bin/python repeat_check.py 8
.venv/bin/python make_chart.py
```

The scripts print to the terminal; the files in `outputs/` were made by
redirecting that output. `graphiti_story.py` also writes
`outputs/token_usage.json`, and `repeat_check.py` writes one JSON file per
model and episode file.

## Versions and licences (as run on 2026-12-04)

| Component | Version | Licence |
|---|---|---|
| `graphiti-core` | 0.32.1 (tag `v0.32.1`, commit `b22ae9eb76e7caeb285396f1838c85ef1c35494e`, released 2026-11-24) | Apache-2.0 |
| `falkordblite` | 0.13.0 (import name `redislite`) | bundles Redis and the FalkorDB module; the package declares `BSD-3-Clause AND (SSPL-1.0 OR AGPL-3.0-only) AND (RSALv2 OR SSPL-1.0 OR AGPL-3.0-only) AND Apache-2.0 AND ...` (read the package metadata before you ship it in a product; this lab only installs and calls it) |
| `openai` (Python client) | 3.63.0 | Apache-2.0 |
| `matplotlib` | 3.11.2 | Matplotlib licence (BSD-style) |
| Python | 3.12.3 | |

Models: `gpt-6-luna` for extraction and comparison (the default of
`graphiti-core` 0.32.1), `text-embedding-3-small` for embeddings. The larger
`gpt-6-sol` was used only for one repeat check. The Kuzu extra that older
Graphiti tutorials mention no longer exists in 0.32.1; the embedded options
are `graphiti-core[falkordblite]` (used here) and `graphiti-core[relate]`.

All code in this folder was written for the book against the public API.
Nothing is copied from the Graphiti repository or its examples.

## What was measured

One canonical run (`outputs/part_b_graphiti.txt`, `outputs/token_usage.json`,
run at 21:24 UTC on 2026-12-04, `gpt-6-luna`):

| Episode | LLM calls | Input tokens | Output tokens |
|---|---|---|---|
| wiki page (10 Feb) | 2 | 3,066 | 221 |
| March announcement (read 8 Jul) | 5 | 6,137 | 335 |
| board seat (2 Sep) | 3 | 4,175 | 162 |
| **Total** | 10 | 13,378 | 718 |

Embeddings: 303 tokens in 17 calls. At the listed prices on that day
(`gpt-6-luna` $0.10 per million input tokens and $0.50 per million output
tokens; `text-embedding-3-small` $0.02 per million) the run cost about
$0.0017.

Repeat checks, 8 fresh graphs each (files `outputs/part_b_repeat_*`):

| Episodes | Model | Old edge closed at 2026-03-16 | Notes |
|---|---|---|---|
| `episodes.json` | `gpt-6-luna` | 5 of 8 | 2 runs extracted nothing from the March episode; 1 run extracted the facts and did not flag the contradiction |
| `episodes.json` | `gpt-6-sol` | 4 of 8 | in the other 4 the facts were extracted and the contradiction was not flagged |
| `episodes_explicit.json` | `gpt-6-luna` | 16 of 16 (two batches of 8) | batch 1: the board-seat edge is absent in 2 runs; batch 2 records every edge |
| `episodes_explicit.json` | `gpt-6-sol` | 8 of 8 | |

The board seat (a fact that should coexist) was never closed in any run.
`outputs/part_b_graphiti_miss.txt` is the full output of one run in which
the March episode yielded no facts: every query keeps answering Dana.

These are small samples of one toy story. They show that the outcome varies
from run to run and with the wording of the source; they are not failure
rates for the library in general.

## API spend

Recorded token totals across all runs kept in `outputs/`: 362,138 input and
19,843 output tokens with `gpt-6-luna` (26 runs, about $0.05) and 263,431
input and 15,717 output tokens with `gpt-6-sol` (16 runs, about $0.68).
With a few unrecorded development runs the whole chapter cost under $1.

## Things that will differ when you run it

- The ledger timestamps (`created_at`, `expired_at`) are wall-clock times of
  your run. Graphiti stamps them itself.
- The extracted fact sentences and the token counts vary slightly between
  runs. The old edge may stay open; run it again, or use
  `data/episodes_explicit.json`, and read the chapter's section "It did not
  always work".
