# Chapter 11 lab: agent memory with Graphiti and Mem0

One short conversation, three sessions, facts that change. The same turns go
into two open-source memory libraries, and the same five questions come out.

- **Scenario** (`data/conversation.json`): Lena Ortiz, an account manager,
  talks to her assistant agent Atlas in February, March and July 2026. She
  moves from Lisbon to Berlin, flips a scheduling preference, and learns in
  July that her client's CTO changed in March. A fourth, live session in
  December drives the agent loop.
- **Everything is embedded.** No Docker, no server: Graphiti writes to
  FalkorDBLite (a file), Mem0 to an on-disk Qdrant collection, classic Mem0
  also to a Kuzu graph file. All of it lands in `work/` (git-ignored).
- **Models** (OpenAI API, key read from `OPENAI_API_KEY`, never printed):
  `gpt-4o-mini` for every LLM call, `text-embedding-3-small` for embeddings.

## Libraries, versions, licences

| Library | Version | Licence | Backend used here | Ran? |
|---|---|---|---|---|
| `graphiti-core` (getzep/graphiti) | 0.32.1 (PyPI) | Apache-2.0 | FalkorDBLite 0.13.0, embedded | yes |
| `mem0ai` (mem0ai/mem0) | 2.2.1 (PyPI) | Apache-2.0 | Qdrant 1.20.0 local path + SQLite history | yes |
| `mem0ai`, last 1.x release | 1.0.11 (PyPI) | Apache-2.0 | same, plus Kuzu 0.11.3 graph store | yes |

FalkorDBLite (`falkordblite` 0.13.0) bundles Redis and the FalkorDB module. Its
declared licence expression includes source-available and copyleft terms
(`SSPL-1.0 OR AGPL-3.0-only`, `RSALv2 OR SSPL-1.0 OR AGPL-3.0-only`) next to
BSD, MIT and Apache-2.0 parts. The lab only installs and calls it; read the
package metadata before you ship it inside a product.

Notes that cost time and are worth knowing:

- `graphiti-core` 0.32.1 has no Kuzu driver any more. The embedded options
  are `graphiti-core[falkordblite]` (Python 3.12+) and the `relate` driver.
- `mem0ai` 2.x is a different algorithm from the Mem0 paper: one LLM call
  that only ever ADDs. The paper's ADD/UPDATE/DELETE/NOOP gate and graph
  memory are gone from the open-source library (graph memory is a hosted
  feature now). That is why `05_mem0_classic.py` runs the last 1.x release
  in a second environment.
- `mem0ai[graph]==1.0.11` does not install here (it builds a PostgreSQL
  client). Installing `mem0ai==1.0.11 kuzu rank-bm25` is enough.
- Mem0 2.x has no date argument on `add()` in the open-source library
  (`timestamp=` is hosted-only), so the scripts put the session date in the
  message text.
- Both libraries send telemetry by default. `common.py` switches both off
  (`GRAPHITI_TELEMETRY_ENABLED=false`, `MEM0_TELEMETRY=false`).

## Install

```bash
cd labs/ch11-agent-memory
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# second, small environment for the classic Mem0 script only
uv venv work/venv-classic --python 3.12
uv pip install --python work/venv-classic/bin/python -r requirements-classic.txt
```

## Run (in this order)

```bash
export HF_HOME=/path/to/model-cache       # optional: fastembed's BM25 model goes here

.venv/bin/python 01_graphiti_ingest.py        # write 6 turns into Graphiti
.venv/bin/python 09_show_graph.py             # print the stored facts (no LLM)
.venv/bin/python 02_graphiti_search.py        # six search recipes
.venv/bin/python 03_graphiti_agent.py naive   # recall, answer, write back
.venv/bin/python 03_graphiti_agent.py careful # the same loop, two fixes
.venv/bin/python 07_repeatability.py          # same search, 10 fresh processes
.venv/bin/python 10_retrieval_diagnostic.py   # why the top six changes (copies)
.venv/bin/python 08_graphiti_communities.py   # community nodes (on a copy)
.venv/bin/python 04_mem0_current.py           # Mem0 2.2.1
work/venv-classic/bin/python 05_mem0_classic.py   # Mem0 1.0.11 + graph
.venv/bin/python 06_compare.py                # side by side + the chart
```

Each script prints to the screen and saves the same text to `outputs/`.
The chapter's listings are excerpts of these files; a few long source lines
were re-wrapped to 78 columns after the run (no change in behaviour).
`06_compare.py` also writes `figures/ch11/fig-11-16-lab-tokens.png`.

## Files

| File | What it does |
|---|---|
| `common.py` | Models, paths, the Graphiti client on embedded FalkorDB, a `Tee` printer |
| `meter.py` | Counts OpenAI tokens the same way for every library (wraps the SDK) |
| `agent_loop.py` | `recall()`, `answer()`, `remember()`: the three steps of one agent turn |
| `01` to `09` | The scripts above (`09` only reads the database) |
| `10_retrieval_diagnostic.py` | Prints the keyword list, the cosine list and the fused top six from 10 fresh processes. Works on copies in `work/diag/`, never on `work/graphiti.db`; one embedding call, no LLM call |
| `data/conversation.json` | The sessions, the five questions, the live session |
| `outputs/` | Captured output, exactly as printed, plus JSON with token counts |

## What was measured (run of 2026-12-04)

Tokens for the six conversation turns (write) and the five questions (query),
from `outputs/06_compare.txt`:

| System | Write: LLM calls | in | out | Query: LLM calls | in | out | Query embedding tokens |
|---|---|---|---|---|---|---|---|
| Graphiti 0.32.1 | 26 | 42,187 | 1,359 | 0 | 0 | 0 | 43 |
| Mem0 2.2.1 | 6 | 47,552 | 385 | 0 | 0 | 0 | 58 |
| Mem0 1.0.11 + graph | 30 | 22,297 | 2,905 | 5 | 789 | 144 | 63 |

Other measured numbers used in the chapter:

- Graphiti stored 6 episodes, 10 entity nodes, 9 facts (3 of them closed).
- One cross-encoder rerank of one question: 8 LLM calls, 692 input tokens.
- Agent loop, three turns: recall 0 LLM tokens; answer 3 calls, 784 in;
  write-back 10 calls, 19,494 in (naive run).
- Repeatability: 10 fresh processes on one graph gave 2 different sets of
  top-6 facts; in 3 of 10 the current CTO's fact was missing.
- Diagnostic (`outputs/10_retrieval_diagnostic.txt`): with one fixed
  question vector, 10 fresh processes on 10 identical copies gave 1 cosine
  list, 1 keyword query string, 4 keyword lists (order and scores) and 2
  top-6 sets; the fusion step alone gave 1 order in 1,000 repeats; the
  keyword order decided whether the current CTO's fact was retrieved
  (7 processes yes, 3 no).
- Community build: 2 community nodes, 10 LLM calls, 3,469 input tokens.

**Spend.** Roughly 0.7 million `gpt-4o-mini` input tokens over all
development runs, about US$0.15 at the list price on the day. The cap was
US$3.

## Honest caveats

- The scripts call an LLM, so a rerun will not reproduce the text of every
  fact word for word. The counts and shapes were stable across my reruns; the
  agent's first answer was not (see `07_repeatability.py`).
- Six turns and five questions are a demonstration, not a benchmark. Nothing
  here ranks the libraries.
- The `0.32.1` and `2.2.1` behaviour described here was read from the
  installed source and confirmed by running it. Both projects move fast.
