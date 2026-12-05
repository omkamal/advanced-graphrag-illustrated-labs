"""The same conversation in Mem0 (current release, embedded Qdrant).

Run:  .venv/bin/python 04_mem0_current.py
Output: outputs/04_mem0_current.txt, outputs/mem0_current.json
"""
import json
import shutil

import meter
from common import EMBED_MODEL, LLM_MODEL, OUT, WORK, Tee, load_conversation

from mem0 import Memory   # after common: it sets MEM0_DIR and telemetry off

meter.install()
say = Tee("04_mem0_current.txt")
convo = load_conversation()
USER = {"user_id": convo["user_id"]}

shutil.rmtree(WORK / "mem0", ignore_errors=True)      # start empty
(WORK / "mem0").mkdir(parents=True)
memory = Memory.from_config({
    "llm": {"provider": "openai",
            "config": {"model": LLM_MODEL, "temperature": 0}},
    "embedder": {"provider": "openai", "config": {"model": EMBED_MODEL}},
    "vector_store": {"provider": "qdrant", "config": {
        "collection_name": "lena", "path": str(WORK / "mem0" / "qdrant"),
        "on_disk": True}},
    "history_db_path": str(WORK / "mem0" / "history.db"),
})

# --- write: one add() per conversation turn -------------------------------
with meter.phase("write"):
    for session in convo["sessions"]:
        for turn in session["turns"]:
            # The open-source add() has no date argument (timestamp= is a
            # hosted-platform feature), so the session date goes in the text.
            stamp = f"(Message sent on {session['date'][:10]}.) "
            result = memory.add(
                [{"role": "user", "content": stamp + turn["user"]},
                 {"role": "assistant", "content": turn["assistant"]}],
                user_id=convo["user_id"])
            for item in result["results"]:
                say(f"{session['label']:<9}{item['event']:<7}"
                    f"{item['memory'][:62]}")

stored = memory.get_all(filters=USER)["results"]
say()
say(f"store: {len(stored)} memories")
for item in sorted(stored, key=lambda m: m["created_at"]):
    say(f"  {item['created_at'][:10]}  {item['memory'][:66]}")

# --- read: the same five questions ----------------------------------------
say()
record = {}
with meter.phase("query"):
    for q in convo["questions"]:
        hits = memory.search(q["text"], filters=USER, top_k=4)["results"]
        say(f"{q['id']}  {q['text']}")
        for hit in hits:
            say(f"  {hit['score']:.2f}  {hit['memory'][:68]}")
        record[q["id"]] = [{"memory": h["memory"],
                            "score": round(h["score"], 3)} for h in hits]

# --- edit by hand: update, delete, and the audit trail ---------------------
target = next(m for m in stored if "morning" in m["memory"]
              and "afternoon" not in m["memory"])
say()
say("manual update, then delete, of one memory:")
with meter.phase("edit"):
    memory.update(target["id"], text="Until March 2026, User preferred "
                                     "client calls in the morning")
    memory.delete(target["id"])
for event in memory.history(target["id"]):
    say(f"  {event['event']:<7}old={str(event['old_memory'])[:28]!r:<32}"
        f"new={str(event['new_memory'])[:28]!r}")
say(f"  get() after delete -> {memory.get(target['id'])}")

say()
say("tokens (this lab's meter):")
for name in ("write", "query", "edit"):
    say("  " + meter.line(name))
(OUT / "mem0_current.json").write_text(json.dumps({
    "meter": meter.snapshot(), "memories": len(stored),
    "store": [m["memory"] for m in stored], "answers": record}, indent=2))
say.save()
memory.close()
