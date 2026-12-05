"""The same conversation in classic Mem0 (1.0.11): the four-way gate of
the Mem0 paper, plus graph memory on an embedded Kuzu database.

This script needs its own environment, because graph memory and the
UPDATE/DELETE gate were removed from the open-source library in 2.0:
    uv venv work/venv-classic --python 3.12
    uv pip install --python work/venv-classic/bin/python \
        -r requirements-classic.txt
    work/venv-classic/bin/python 05_mem0_classic.py
Output: outputs/05_mem0_classic.txt, outputs/mem0_classic.json
"""
import json
import shutil

import meter
from common import EMBED_MODEL, LLM_MODEL, OUT, WORK, Tee, load_conversation

from mem0 import Memory   # after common: it sets MEM0_DIR and telemetry off

meter.install()
say = Tee("05_mem0_classic.txt")
convo = load_conversation()
USER = convo["user_id"]
HOME = WORK / "mem0-classic"

shutil.rmtree(HOME, ignore_errors=True)               # start empty
HOME.mkdir(parents=True)
memory = Memory.from_config({
    "llm": {"provider": "openai",
            "config": {"model": LLM_MODEL, "temperature": 0}},
    "embedder": {"provider": "openai", "config": {"model": EMBED_MODEL}},
    "vector_store": {"provider": "qdrant", "config": {
        "collection_name": "lena", "path": str(HOME / "qdrant"),
        "on_disk": True}},
    "graph_store": {"provider": "kuzu",
                    "config": {"db": str(HOME / "graph.kuzu")}},
    "history_db_path": str(HOME / "history.db"),
})

# --- write: one add() per conversation turn -------------------------------
with meter.phase("write"):
    for session in convo["sessions"]:
        for turn in session["turns"]:
            stamp = f"(Message sent on {session['date'][:10]}.) "
            result = memory.add(
                [{"role": "user", "content": stamp + turn["user"]},
                 {"role": "assistant", "content": turn["assistant"]}],
                user_id=USER)
            for item in result["results"]:
                was = item.get("previous_memory")
                say(f"{session['label']:<9}{item['event']:<7}"
                    f"{item['memory'][:60]}")
                if was:
                    say(f"{'':<16}was: {was[:55]}")
            graph = result.get("relations", {})
            for gone in graph.get("deleted_entities", []):
                for row in gone:
                    say(f"{session['label']:<9}GRAPH-  {row['source']} "
                        f"-{row['relationship']}-> {row['target']}")
            for new in graph.get("added_entities", []):
                for row in new:
                    say(f"{session['label']:<9}GRAPH+  {row['source']} "
                        f"-{row['relationship']}-> {row['target']}")

stored = memory.get_all(user_id=USER)
say()
say(f"store: {len(stored['results'])} memories, "
    f"{len(stored.get('relations', []))} graph edges")
for item in stored["results"]:
    say(f"  {item['memory'][:70]}")
for row in stored.get("relations", []):
    say(f"  ({row['source']}) -{row['relationship']}-> ({row['target']})")

# --- read: the same five questions ----------------------------------------
say()
record = {}
with meter.phase("query"):
    for q in convo["questions"]:
        found = memory.search(q["text"], user_id=USER, limit=4)
        say(f"{q['id']}  {q['text']}")
        for hit in found["results"]:
            say(f"  {hit['score']:.2f}  {hit['memory'][:68]}")
        for row in found.get("relations", [])[:3]:
            say(f"  graph: ({row['source']}) -{row['relationship']}-> "
                f"({row['destination']})")
        record[q["id"]] = {
            "memories": [h["memory"] for h in found["results"]],
            "relations": found.get("relations", [])}

# --- the audit trail of every memory that was changed ----------------------
say()
say("history of memories that were updated or deleted:")
seen = set()
for path in [HOME / "history.db"]:
    import sqlite3
    rows = sqlite3.connect(path).execute(
        "SELECT memory_id, event, old_memory, new_memory FROM history "
        "ORDER BY rowid").fetchall()
changed = {r[0] for r in rows if r[1] != "ADD"}
for memory_id, event, old, new in rows:
    if memory_id in changed:
        say(f"  {memory_id[:8]}  {event:<7}old={str(old)[:24]!r:<28}"
            f"new={str(new)[:24]!r}")

say()
say("tokens (this lab's meter):")
for name in ("write", "query"):
    say("  " + meter.line(name))
(OUT / "mem0_classic.json").write_text(json.dumps({
    "meter": meter.snapshot(), "memories": len(stored["results"]),
    "store": [m["memory"] for m in stored["results"]],
    "graph": stored.get("relations", []), "answers": record}, indent=2))
say.save()
