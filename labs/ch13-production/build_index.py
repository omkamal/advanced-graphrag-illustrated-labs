"""Build the two indexes the routes need, and count what they cost.

1. Vector index: one chunk per two lines of a contract, each chunk
   prefixed with the contract's first line, embedded once.
2. Graph: a language model reads each document once and fills a
   fixed form; we write the graph ourselves from the forms.

The script then checks the extracted forms against the records the
corpus was generated from, so construction quality is measured and
not assumed.

    python build_index.py                # the form we kept
    python build_index.py --loose-form   # our first attempt
    python build_index.py --reuse-forms  # reload the graph from
                                         # the saved forms
    python build_index.py --no-own-edges # our first graph, in
                                         # which Tessera Freight
                                         # was party to nothing
"""
import json
import sys

import numpy as np

from common import (LLM, WORK, Meter, chat, embed, load_docs,
                    load_records, open_graph)

US = "Tessera Freight"

LOOSE_FORM = """Read the contract and fill this JSON form. Use
only what the text says.
{"id": "TF-000", "counterparty": "", "type": "",
 "governing_law": "", "start_year": 0, "term_years": 0,
 "notice_days": 0, "liability_cap_eur": 0,
 "indemnifier": "", "indemnified": "", "indemnity_covers": "",
 "indemnity_survives_termination": false,
 "confidentiality_years": 0,
 "termination_triggers": []}
Rules: "type" is one of supply agreement, services agreement,
software licence, equipment lease. "governing_law" is the place
name without "the". "termination_triggers" uses only these words:
insolvency, change of control, material breach, convenience."""

# The loose form above was our first attempt. Its sample id was
# copied into a record, several "counterparty" fields came back as
# "Tessera Freight and X", and "indemnity_covers" came back as free
# text. The tight form names the allowed values for every field
# that a query will later filter on.
TIGHT_FORM = """Read the contract and fill this JSON form. Use
only what the text says.
{"id": "", "counterparty": "", "type": "",
 "governing_law": "", "start_year": 0, "term_years": 0,
 "notice_days": 0, "liability_cap_eur": 0,
 "indemnifier": "", "indemnified": "", "indemnity_covers": "",
 "indemnity_survives_termination": false,
 "confidentiality_years": 0,
 "termination_triggers": []}
Rules: "id" is the contract reference, such as TF-123.
"counterparty" is the one company that is not Tessera Freight.
"type" is one of: supply agreement, services agreement, software
licence, equipment lease. "governing_law" is the place name
without "the". "indemnity_covers" is one of: data breaches,
intellectual property claims, product defects, personal injury.
"termination_triggers" uses only these words: insolvency, change
of control, material breach, convenience."""

MEMO_FORM = """Read the memo and return JSON of the form
{"subsidiaries": [{"company": "", "parent": ""}]}
with one entry for every subsidiary the memo names."""


def chunks_of(docs: dict[str, str]) -> list[dict]:
    out = []
    for stem, text in docs.items():
        lines = text.strip().split("\n")
        head, body = lines[0], lines[1:]
        if stem == "group-memo":
            out.append({"doc": stem, "text": text.strip()})
            continue
        for i in range(0, len(body), 2):
            piece = " ".join(body[i:i + 2])
            out.append({"doc": stem, "text": f"{head} {piece}"})
    return out


def build_vector(docs: dict[str, str]) -> Meter:
    m = Meter()
    chunks = chunks_of(docs)
    vecs = embed(m, [c["text"] for c in chunks])
    WORK.mkdir(exist_ok=True)
    np.save(WORK / "chunks.npy", vecs)
    (WORK / "chunks.json").write_text(json.dumps(chunks))
    print(f"vector index: {len(chunks)} chunks, "
          f"{m.embed_tokens} embedding tokens, 0 LLM calls")
    return m


def extract(docs: dict[str, str],
            form: str) -> tuple[list[dict], list, Meter]:
    m = Meter()
    forms = []
    for stem, text in docs.items():
        if stem == "group-memo":
            continue
        f = json.loads(chat(m, form, text, json_mode=True))
        f["file"] = stem + ".txt"
        forms.append(f)
    memo = json.loads(chat(m, MEMO_FORM, docs["group-memo"],
                           json_mode=True))["subsidiaries"]
    (WORK / "forms.json").write_text(json.dumps(forms, indent=1))
    (WORK / "memo.json").write_text(json.dumps(memo, indent=1))
    print(f"extraction: {m.calls} LLM calls, {m.tokens_in} tokens "
          f"in, {m.tokens_out} out, {m.seconds:.0f} s")
    return forms, memo, m


def load_graph(forms: list[dict], memo: list[dict],
               own_edges: bool = True) -> None:
    g = open_graph()
    try:
        g.delete()
    except Exception:           # first run: no graph to delete yet
        pass
    g = open_graph()
    for f in forms:
        g.query(
            "MERGE (a:Company {name: $cp}) "
            "MERGE (c:Contract {id: $id}) "
            "SET c.type = $type, c.governing_law = $law, "
            "c.start_year = $year, c.term_years = $term, "
            "c.notice_days = $notice, c.liability_cap_eur = $cap, "
            "c.confidentiality_years = $conf, c.source = $src "
            "MERGE (a)-[:PARTY_TO]->(c) "
            "MERGE (x:Company {name: $by}) "
            "MERGE (y:Company {name: $to}) "
            "MERGE (x)-[i:INDEMNIFIES {contract_id: $id}]->(y) "
            "SET i.covers = $covers, "
            "i.survives_termination = $surv",
            {"cp": f["counterparty"], "id": f["id"],
             "type": f["type"], "law": f["governing_law"],
             "year": f["start_year"], "term": f["term_years"],
             "notice": f["notice_days"],
             "cap": f["liability_cap_eur"],
             "conf": f["confidentiality_years"],
             "src": f["file"],
             "by": f["indemnifier"], "to": f["indemnified"],
             "covers": f["indemnity_covers"],
             "surv": f["indemnity_survives_termination"]})
        if own_edges:           # missing from our first graph
            g.query("MATCH (c:Contract {id: $id}) "
                    "MERGE (u:Company {name: $us}) "
                    "MERGE (u)-[:PARTY_TO]->(c)",
                    {"id": f["id"], "us": US})
        for t in f["termination_triggers"]:
            g.query("MATCH (c:Contract {id: $id}) "
                    "MERGE (t:Trigger {name: $t}) "
                    "MERGE (c)-[:TERMINABLE_ON]->(t)",
                    {"id": f["id"], "t": t})
    for s in memo:
        g.query("MERGE (a:Company {name: $a}) "
                "MERGE (b:Company {name: $b}) "
                "MERGE (a)-[:SUBSIDIARY_OF]->(b)",
                {"a": s["company"], "b": s["parent"]})
    n = g.query("MATCH (n) RETURN count(n)").result_set[0][0]
    e = g.query("MATCH ()-[r]->() RETURN count(r)").result_set[0][0]
    print(f"graph: {n} nodes, {e} edges")


def check(forms: list[dict], memo: list[dict]) -> None:
    """Field-by-field comparison with the generating records."""
    truth = load_records()
    recs = {r["id"]: r for r in truth["contracts"]}
    pairs = [("id", "id"), ("counterparty", "party"),
             ("type", "type"),
             ("governing_law", "law"), ("start_year", "year"),
             ("term_years", "term_years"),
             ("notice_days", "notice_days"),
             ("liability_cap_eur", "cap_eur"),
             ("indemnifier", "indemnifier"),
             ("indemnified", "indemnified"),
             ("indemnity_covers", "covers"),
             ("indemnity_survives_termination",
              "indemnity_survives"),
             ("confidentiality_years", "conf_years"),
             ("termination_triggers", "triggers")]
    good = total = 0
    for f in forms:
        r = recs[f["file"][:-4]]
        for a, b in pairs:
            got, want = f[a], r[b]
            if b == "law":
                want = want.replace("the ", "")
            if b == "triggers":
                got = sorted(got)
            total += 1
            if got == want:
                good += 1
            else:
                print(f"  wrong {f['file']} {a}: {got!r}, "
                      f"should be {want!r}")
    want_subs = {(s, p) for p, ss in truth["parents"].items()
                 for s in ss}
    got_subs = {(s["company"], s["parent"]) for s in memo}
    print(f"extraction check: {good} of {total} contract fields "
          f"correct; {len(want_subs & got_subs)} of "
          f"{len(want_subs)} subsidiary links correct")


def main() -> None:
    docs = load_docs()
    words = sum(len(t.split()) for t in docs.values())
    print(f"corpus: {len(docs)} documents, {words} words")
    mv = build_vector(docs)
    loose = "--loose-form" in sys.argv
    print("form:", "loose (first attempt)" if loose else "tight")
    if "--reuse-forms" in sys.argv:    # no model calls
        forms = json.loads((WORK / "forms.json").read_text())
        memo = json.loads((WORK / "memo.json").read_text())
        mg = Meter()
    else:
        forms, memo, mg = extract(docs, LOOSE_FORM if loose
                                  else TIGHT_FORM)
    load_graph(forms, memo,
               own_edges="--no-own-edges" not in sys.argv)
    check(forms, memo)
    print(f"model: {LLM}")
    print(f"index cost: vector ${mv.usd():.5f}, "
          f"graph ${mg.usd():.5f}")
    (WORK / "index_cost.json").write_text(json.dumps(
        {"vector_embed_tokens": mv.embed_tokens,
         "graph_calls": mg.calls, "graph_tokens_in": mg.tokens_in,
         "graph_tokens_out": mg.tokens_out,
         "vector_usd": mv.usd(), "graph_usd": mg.usd()}))


if __name__ == "__main__":
    main()
