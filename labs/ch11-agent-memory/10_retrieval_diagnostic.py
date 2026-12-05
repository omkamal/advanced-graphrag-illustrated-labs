"""Where does the changing top six of 07_repeatability.py come from?

Hybrid search fuses two ranked lists: a keyword list and a cosine list.
This script looks at each list, and at the fused result, from several
fresh processes. It never opens work/graphiti.db: every process gets
its own byte-for-byte copy in work/diag/, deleted at the end.

The question is embedded ONCE, in the parent, and every child reuses
that vector. So the children make no API call at all, and anything that
differs between them comes from the library and the embedded database.

Run after 01_graphiti_ingest.py:  .venv/bin/python 10_retrieval_diagnostic.py
Output: outputs/10_retrieval_diagnostic.txt
"""
import asyncio
import json
import shutil
import subprocess
import sys
from collections import Counter

from common import (EMBED_MODEL, GROUP, WORK, Tee, build_graphiti,
                    load_conversation)

RUNS = 10        # fresh processes, as in 07_repeatability.py
TOP = 6          # what the plain recall() asks for
PAUSE = 3.0      # seconds a child waits before asking a second time
DIAG = WORK / "diag"
VECTOR = DIAG / "question-vector.json"
PRIYA = "Priya Raman has been the CTO"


def keyword_query(question: str) -> str:
    """The keyword query string the library sends to the database."""
    from graphiti_core.driver.falkordb.fulltext import (
        build_falkor_fulltext_query)
    return build_falkor_fulltext_query(question, [GROUP])


async def keyword_rows(graphiti, question: str) -> list:
    """The keyword list as the database returns it: (fact, score)."""
    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.graph_queries import get_relationships_query

    cypher = (
        get_relationships_query("edge_name_and_fact", limit=2 * TOP,
                                provider=GraphProvider.FALKORDB)
        + " YIELD relationship AS rel, score"
          " RETURN rel.fact AS fact, score"
          " ORDER BY score DESC LIMIT $limit")
    records, _, _ = await graphiti.driver.execute_query(
        cypher, query=keyword_query(question), limit=2 * TOP)
    return [[r["fact"], round(r["score"], 4)] for r in records]


async def child(db_file: str) -> None:
    from graphiti_core.search.search import search
    from graphiti_core.search.search_config_recipes import (
        EDGE_HYBRID_SEARCH_RRF)
    from graphiti_core.search.search_filters import SearchFilters
    from graphiti_core.search.search_utils import (
        edge_fulltext_search, edge_similarity_search, rrf)

    question = load_conversation()["agent_session"]["turns"][0]
    vector = json.loads(VECTOR.read_text())
    graphiti = build_graphiti(db_file)
    driver, nothing = graphiti.driver, SearchFilters()

    # 1. The two lists the library fuses, each twice the size of the cut.
    scored = await keyword_rows(graphiti, question)
    by_words = await edge_fulltext_search(driver, question, nothing,
                                          [GROUP], 2 * TOP)
    by_meaning = await edge_similarity_search(
        driver, vector, None, None, nothing, [GROUP], 2 * TOP, 0.6)
    fact = {e.uuid: e.fact for e in by_words + by_meaning}

    # 2. The library's own fusion, on exactly those two lists.
    ids, scores = rrf([[e.uuid for e in by_words],
                       [e.uuid for e in by_meaning]])

    # 3. The whole library search path, with the vector handed in.
    config = EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True)
    config.limit = TOP
    found = await search(graphiti.clients, question, [GROUP], config,
                         nothing, query_vector=vector)

    # 4. The keyword list again, in the same process, after a pause.
    await asyncio.sleep(PAUSE)
    scored_later = await keyword_rows(graphiti, question)

    await graphiti.close()
    print("DIAG " + json.dumps({
        "query": keyword_query(question),
        "scored": scored,
        "scored_later": scored_later,
        "by_words": [e.fact for e in by_words],
        "by_meaning": [e.fact for e in by_meaning],
        "fused": [[fact[u], round(s, 3)] for u, s in zip(ids, scores)],
        "found": [e.fact for e in found.edges],
    }))


def short(text: str, width: int = 30) -> str:
    return text if len(text) <= width else text[:width - 2] + ".."


async def parent() -> None:
    from graphiti_core.embedder.openai import (OpenAIEmbedder,
                                               OpenAIEmbedderConfig)
    from graphiti_core.search.search_utils import rrf

    say = Tee("10_retrieval_diagnostic.txt")
    question = load_conversation()["agent_session"]["turns"][0]
    shutil.rmtree(DIAG, ignore_errors=True)
    DIAG.mkdir()
    embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(embedding_model=EMBED_MODEL))
    vector = await embedder.create(input_data=[question.replace("\n", " ")])
    VECTOR.write_text(json.dumps(list(vector)))

    runs = []
    for n in range(1, RUNS + 1):
        copy = DIAG / f"run-{n:02d}.db"
        shutil.copyfile(WORK / "graphiti.db", copy)
        out = subprocess.run(
            [sys.executable, __file__, "child", f"diag/{copy.name}"],
            capture_output=True, text=True, check=True)
        line = next(x for x in out.stdout.splitlines()
                    if x.startswith("DIAG "))
        runs.append(json.loads(line[len("DIAG "):]))

    say(f"question: {question}")
    say(f"{RUNS} fresh processes, each on its own copy of the graph;")
    say("one embedding call in total, the same vector in every process")
    say()

    # Control: the fusion step alone, same two lists, many times.
    lists = [runs[0]["by_words"], runs[0]["by_meaning"]]
    orders = {tuple(rrf(lists)[0]) for _ in range(1000)}
    say(f"fusion alone, same two lists, 1000 times: "
        f"{len(orders)} distinct order(s)")
    say()

    def tally(key, cut=None):
        return Counter(json.dumps(r[key][:cut]) for r in runs)

    cosine, words = tally("by_meaning"), tally("by_words")
    scores, later = tally("scored"), tally("scored_later")
    same_later = sum(r["scored"] == r["scored_later"] for r in runs)
    six = Counter(json.dumps(sorted(r["found"])) for r in runs)
    agree = sum([f for f, _ in r["fused"][:TOP]] == r["found"]
                for r in runs)
    say(f"distinct keyword query strings:            "
        f"{len({r['query'] for r in runs})}")
    say(f"distinct cosine lists (order):             {len(cosine)}")
    say(f"distinct keyword lists (order):            {len(words)}")
    say(f"distinct keyword lists (order and scores): {len(scores)}")
    say(f"  the same again after {PAUSE:.0f} s, same process:  "
        f"{same_later} of {RUNS} processes")
    say(f"  distinct lists after the pause:          {len(later)}")
    say(f"distinct top-{TOP} sets from the full search:  {len(six)}")
    say(f"our fusion of the two lists = full search: "
        f"{agree} of {RUNS} processes")
    say()

    say("cosine list (the same in every process):"
        if len(cosine) == 1 else "cosine list of process 1:")
    for rank, text in enumerate(runs[0]["by_meaning"], 1):
        say(f"  {rank}  {short(text, 66)}")
    say()

    say("keyword list of each process: rank, score, fact")
    for n, run in enumerate(runs, 1):
        has = any(PRIYA in f for f in run["found"])
        say(f"process {n:>2}   Priya's fact in the top {TOP}: "
            f"{'yes' if has else 'NO'}")
        for rank, (text, score) in enumerate(run["scored"], 1):
            say(f"  {rank}  {score:>7.4f}  {short(text, 58)}")
    say()

    say("fused scores around the cut, by keyword-list order:")
    seen = set()
    for run in runs:
        key = json.dumps(run["by_words"])
        if key in seen:
            continue
        seen.add(key)
        count = words[key]
        say(f"  keyword order seen in {count} of {RUNS} processes")
        for rank, (text, score) in enumerate(run["fused"][:TOP + 2], 1):
            cut = "  <- cut" if rank == TOP else ""
            say(f"    {rank}  {score:.3f}  {short(text, 52)}{cut}")
    say()

    with_priya = Counter()
    for run in runs:
        key = json.dumps(run["by_words"])
        with_priya[key, any(PRIYA in f for f in run["found"])] += 1
    say("keyword order against the outcome:")
    for index, key in enumerate(dict.fromkeys(
            json.dumps(r["by_words"]) for r in runs), 1):
        say(f"  order {index}: Priya's fact retrieved in "
            f"{with_priya[key, True]} processes, "
            f"missing in {with_priya[key, False]}")
    say.save()
    shutil.rmtree(DIAG)


if sys.argv[1:2] == ["child"]:
    asyncio.run(child(sys.argv[2]))
else:
    asyncio.run(parent())
