# Chapter 13 lab: three routes, a router, and a bill

Tessera Freight is an invented logistics firm with 24 supplier agreements and
one group-structure memo (25 documents, 2,956 words). The lab indexes that
corpus twice, answers twelve questions three ways, lets a router pick the way,
and reports score, tokens, seconds and dollars for each.

- **vector route**: the five nearest chunks of a NumPy vector index, one
  answer call.
- **graph route**: a Text-to-Cypher agent on LlamaIndex Workflows that repairs
  its own queries, on an embedded FalkorDB (no server, no Docker).
- **sweep route**: every document in the prompt, one answer call, no index.
- **router**: one small model call that labels the question `lookup`,
  `relational` or `overview` and so picks a route.

Every listing in Chapter 13 of the book is cut from these files, and every
output block in the chapter is copied from `outputs/`. Listings are excerpts;
the one comment line `# ... three more events, the prompts, describe() ...`
in Listing 13.1 marks a cut and is not in `agent.py`.

## Where the agent's design comes from

The idea of a bounded repair loop that feeds the database's own error message
back to the model follows Tomaz Bratanic's write-up "Building knowledge graph
agents with LlamaIndex Workflows" (LlamaIndex blog, 15 January 2025) and its
repository <https://github.com/tomasonjo-labs/text2cypher_llama_agent>
(MIT licence). `agent.py` is not a copy of that code. It was written for this
book with its own events (`Brief`, `Draft`, `Complaint`, `Evidence`), its own
steps (`ground`, `draft_query`, `run_query`, `repair_query`, `answer`), a
repair count that travels in the event, an empty-result rule, value hints in
the schema, and FalkorDB in place of Neo4j. Only the import lines and the
`@step` / `Context` / `StartEvent` / `StopEvent` signatures that the library
requires are shared.

## Files

| File | What it is |
|---|---|
| `make_corpus.py` | Writes `data/contracts/*.txt`, `data/records.json` (the facts the corpus was generated from) and `data/questions.json` (12 questions with gold answers). Seeded; no model call. |
| `common.py` | The meter (calls, tokens, seconds, dollars), the two model calls, the scoring rules. |
| `build_index.py` | Builds the vector index and the graph, then checks every extracted field against `data/records.json`. |
| `agent.py` | The graph route. Listings 13.1 and 13.2. |
| `routes.py` | The three routes and the router. Listing 13.4. |
| `one_question.py` | One question through the graph route, every step printed, wrapped to 66 columns. Listings 13.3 and 13.5. |
| `evaluate.py` | The harness. Listing 13.6 is its printed summary. |
| `make_charts.py` | Draws `figures/ch13/fig-13-07-bench-verdict.png` (PUBLISHED numbers typed in from Table 3 of the GraphRAG-Bench paper; not measured here) and `figures/ch13/fig-13-09-lab-routes.png` (from `outputs/eval_runs.json`). |
| `research-notes.md` | Sources read for the chapter, what each says, and what could not be verified. |

## Setup

Python 3.12 (a requirement of `falkordblite`) and an OpenAI API key in the
environment. No Docker, no database server, no GPU.

```bash
cd labs/ch13-production
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...        # never written to any file here
```

## Run

```bash
.venv/bin/python make_corpus.py                  > outputs/make_corpus.txt
.venv/bin/python build_index.py                  > outputs/build_index.txt
.venv/bin/python one_question.py --schema        > outputs/one_question_run1.txt
.venv/bin/python evaluate.py --runs 3            > outputs/evaluate.txt
.venv/bin/python evaluate.py --runs 3 --no-values > outputs/evaluate_no_values.txt
.venv/bin/python make_charts.py                  > outputs/make_charts.txt
```

Other switches: `build_index.py --loose-form` (our first extraction form),
`--no-own-edges` (our first graph, in which Tessera Freight was party to
nothing), `--reuse-forms` (reload the graph from the saved forms with no model
call); `one_question.py "your question"`; `evaluate.py --report` (print the
summary again from the saved runs). The language model can be changed with
the environment variable `CH13_LLM_MODEL`; add its prices to `PRICE` in
`common.py`, or the dollar columns will read zero.

The graph and the vectors live in `.cache/` (git-ignored). Do not run two
scripts that open the graph at the same time.

## Versions and licences

Recorded on 4 December 2026, Python 3.12.3, Linux.

| Package | Version | Licence |
|---|---|---|
| `llama-index-workflows` | 2.26.1 | MIT |
| `falkordblite` | 0.13.0 | Composite. Its metadata gives: `BSD-3-Clause AND (SSPL-1.0 OR AGPL-3.0-only) AND (LicenseRef-RSALv2 OR SSPL-1.0 OR AGPL-3.0-only) AND Apache-2.0 AND GPL-3.0-or-later WITH GCC-exception-3.1 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND (BSD-2-Clause OR CC0-1.0) AND MIT AND BSL-1.0`. The Python wrapper is BSD-3-Clause; the bundled Redis server and FalkorDB module carry the SSPL / AGPL / RSALv2 terms. Fine for running a lab; read those terms before you ship it inside a product or offer it as a service. |
| `falkordb` (client, installed by `falkordblite`) | 1.8.2 | MIT |
| `redis` (client, installed by `falkordblite`) | 8.2.0 | MIT |
| `openai` | 3.63.0 | Apache-2.0 |
| `numpy` | 2.5.5 | BSD-3-Clause (with bundled 0BSD, MIT, Zlib, CC0-1.0 parts) |
| `matplotlib` | 3.11.2 | Matplotlib licence (PSF-style) |

Models: `gpt-6-luna` (0.10 USD per million input tokens, 0.50 per million
output tokens) and `text-embedding-3-small` (0.02 per million), list prices on
4 December 2026. Dollar figures are tokens times these prices, not an invoice.

The corpus, the questions and the code in this folder were written for the
book. The company names are invented.

## What is in `outputs/`

Everything here is as the scripts printed it on 4 December 2026.

| File | What it is |
|---|---|
| `make_corpus.txt` | The corpus generator's report: 24 contracts and 1 memo, 2,956 words, and the gold answers. |
| `build_index.txt` | The build the evaluation ran on: 97 chunks, 25 extraction calls, 56 nodes, 139 edges, 336 of 336 fields correct, vector index 0.00011 USD, graph 0.00347 USD. |
| `build_index_loose_form.txt` | The first extraction form: 304 of 336 fields correct, with every wrong field listed. |
| `build_index_first_graph.txt`, `build_index_reload.txt` | Reloading the graph from the saved forms without, then with, Tessera Freight's own `PARTY_TO` edges (no model calls). |
| `one_question_run1.txt` ... `run5.txt` | The chapter's running question, five times, with the schema printed first. Runs 1 and 5 needed one repair (stray non-ASCII characters after the query); all five answered correctly. Listings 13.3 and 13.5 are run 1. |
| `one_question_first_graph_run1.txt` ... `run3.txt` | The same question on the first graph. Run 1 ends "The graph holds no answer"; runs 2 and 3 reach the right answer. |
| `one_question_R3_tie.txt` | The tie question: `ORDER BY ... LIMIT 1` returns one of two tied rows. |
| `one_question_O4_no_values.txt` | A count by contract type with the value hints removed: the query filters on `'supply'` and `'services'`, which the graph does not store. |
| `evaluate.txt`, `eval_runs.json` | The harness log and every answer of the three runs (144 answers). |
| `evaluate_summary.txt` | The summary printed again from `eval_runs.json` with `evaluate.py --report`, after two summary lines were split to fit 66 columns. Listing 13.6. The numbers are those at the end of `evaluate.txt`. |
| `evaluate_no_values.txt`, `eval_runs_no_values.json`, `evaluate_no_values_summary.txt` | The same for the graph route without value hints (36 answers). |
| `make_charts.txt` | The numbers behind both charts. |
| `earlier/` | Runs made earlier the same day with the first version of `agent.py` (same prompts and model; steps were then named `generate_cypher`, `execute_query`, `correct_cypher`, `summarize`), kept as evidence: the very first evaluation with two bugs in the gold answers (`*_first_run_harness_bugs.*`), a single run, an earlier three-run evaluation whose routed latency left out the router's call, and earlier traces. The chapter quotes none of them; it mentions one in a single sentence (the earlier build in `earlier/build_index_earlier.txt` also extracted 336 of 336 fields correctly). |

## What it showed

Mean of 12 questions and three runs (`outputs/evaluate_summary.txt`):

| policy | lookup | relational | overview | all | tokens | seconds | USD per 1,000 questions |
|---|---|---|---|---|---|---|---|
| vector | 1.00 | 0.42 | 0.22 | 0.54 | 494 | 1.6 | 0.10 |
| graph | 0.92 | 0.94 | 1.00 | 0.95 | 1,276 | 5.0 | 0.32 |
| sweep | 1.00 | 0.97 | 1.00 | 0.99 | 4,080 | 1.7 | 0.48 |
| routed | 1.00 | 0.92 | 0.96 | 0.96 | 1,989 | 4.0 | 0.34 |

- The corpus fits in one prompt, so the route with no index wins on score.
  Its cost is tied to the corpus (about 163 tokens per document per question).
- The vector route is perfect on lookups and poor on joins and counts.
- The graph route answers joins and counts; 8 of its 36 answers needed one
  repair, and all 8 were then correct.
- The router sent 34 of 36 questions to the intended route.
- Without value hints in the schema, one question of twelve was wrong in all
  three runs; with them it was right in all three.

This is 25 documents, 12 questions and one model on one day. It shows a
pattern, not a benchmark.

Spend: about 0.16 USD in the recorded runs (0.055 for the two evaluations the
chapter quotes); under 0.50 USD in all, counting development calls whose
output was not kept. The limit for the lab was 2 USD.

## Things that went wrong on the way

1. **Missing edges.** The first graph gave only the counterparty a `PARTY_TO`
   edge. Queries that match both parties returned nothing. Fixed in
   `build_index.load_graph`; the old behaviour is kept behind `--no-own-edges`.
2. **A loose extraction form.** 32 of 336 fields wrong until the form named
   the allowed values (`--loose-form` reproduces it).
3. **Two bugs in the gold answers.** "German law" was scored as wrong against
   "Germany", and a tie for the highest liability cap was scored as if one
   company held it. Fixed in `make_corpus.py` and `common.score`.
4. **Stray characters.** `gpt-6-luna` sometimes appends a few non-ASCII
   characters to a correct query. FalkorDB rejects it and the repair loop
   returns the query without them. `strip_fence` could filter them; it was
   left as it is so that the loop is seen to work.
5. **Ties.** `ORDER BY ... LIMIT 1` drops a tied row; the graph route loses a
   third of the score on that question in most runs. Not fixed.
6. **Latency of the routed policy** left out the router's call until
   `Meter.add` merged the clocks. Fixed before the runs the chapter quotes.
7. **A rewrite of `agent.py`.** The first version shared step and event
   names, and so whole lines, with the repository named above. It was rewritten in its own structure and every output the chapter
   quotes was recorded again.
