# Chapter 2 lab: a medical property graph, end to end

Schema-typed extraction with LlamaIndex into Neo4j, Leiden communities with
Neo4j GDS, and one LLM-written report per community. Everything here was run
on 2026-12-04; `outputs/` holds the text exactly as printed.

The corpus in `data/` is six short summaries of **made-up** clinical trials.
The drugs (Cardivex, Thrombarin, Glucorel, Insumet) and trials do not exist.

| File | What it does | Output |
|---|---|---|
| `build_graph.py` | Strict schema gate (`SchemaLLMPathExtractor`), `PropertyGraphIndex.from_documents`, writes the typed graph to Neo4j, prints every triple and the token counts. Starts by emptying the database. | `outputs/build_graph.txt` |
| `leiden.cypher`, `run_leiden.py` | Projects the entity graph and runs `gds.leiden.write` with the hierarchy kept. | `outputs/run_leiden.txt` |
| `community_reports.py` | Groups entities by final community, follows `MENTIONS` back to the source chunks, writes one report per community. | `outputs/community_reports.txt`, `outputs/community_reports.json` |
| `leiden_without_phase.py` | Side experiment: the same graph without the PHASE hub nodes (stream mode, writes nothing). | `outputs/leiden_without_phase.txt` |
| `check_label_case.py` | Shows that mixed-case schema labels let zero triples through the strict gate; upper-case labels work. No database needed. | `outputs/check_label_case.txt` |
| `modularity_toy.py` | Checks the hand-worked modularity example (two triangles and a bridge) with NetworkX. | `outputs/modularity_toy.txt` |
| `token_meter.py` | Token counting helper (LlamaIndex `TokenCountingHandler`). | |

## Versions that were run

- Python 3.12.3; packages as pinned in `requirements.txt`
- Neo4j Community 2026.10.2 (GPL-3.0), OpenJDK 21
- Neo4j Graph Data Science 2026.10.2, community licence (the jar from
  https://graphdatascience.ninja/), plus the APOC core jar that ships in the
  server's `labs/` folder (LlamaIndex's Neo4j store calls APOC)
- llama-index-core 0.14.26 (MIT), llama-index-graph-stores-neo4j 0.9.0 (MIT)
- Models: OpenAI `gpt-4o-mini` (temperature 0) and `text-embedding-3-small`

## Run it

Docker is not needed. Download the Neo4j Community tarball, then:

```bash
cp labs/apoc-*-core.jar plugins/                 # inside the Neo4j folder
cp /path/to/neo4j-graph-data-science-2026.10.2.jar plugins/
echo 'dbms.security.procedures.unrestricted=gds.*,apoc.*' >> conf/neo4j.conf
bin/neo4j-admin dbms set-initial-password <your-password>
bin/neo4j start
```

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...            # read from the environment only
export NEO4J_PASSWORD=<your-password>
export NEO4J_URL=bolt://localhost:7687   # the recorded run used a side port
.venv/bin/python build_graph.py
.venv/bin/python run_leiden.py
.venv/bin/python community_reports.py
.venv/bin/python leiden_without_phase.py
```

(The recorded run kept the server under `work/`, which is git-ignored.)

## Measured on the recorded run

- 6 documents, 40 typed triples (CAUSES 8, HAS_PHASE 6, MEASURES 10, TESTS 8, TREATS 8)
- Extraction: 2,589 prompt + 1,989 completion LLM tokens; 10,353 embedding tokens
- Leiden: 5 final communities (8 at the fine level), modularity 0.523, 2 levels
- Without the PHASE nodes: 3 communities, modularity 0.569
- Reports: 1,012 prompt + 387 completion LLM tokens
- Total spend: well under 0.05 US dollars

Extraction is done by a language model, so a rerun can differ by a triple or
two, and the community ids can change with it.

## Things the run taught us (all used in the chapter)

1. Mixed-case labels such as `"Drug"` fail silently under `strict=True`
   (0 triples), because LlamaIndex upper-cases the returned type names.
2. `use_async=True` (the default) stopped with `RuntimeError: Event loop is
   closed` at the embedding step when run as a plain script; `use_async=False`
   works.
3. The dict form of `kg_validation_schema` is the library's backwards-compatible
   format and is loose (a relation passes if either end's type allows it, and
   types missing from the dict allow anything). The list-of-triples form is exact.
4. The gate checks types, not truth: "clots from forming in the heart" was
   accepted as a DISEASE.
5. Modelling the trial phase as a node creates hubs that mix unrelated trials
   into one community report.
