"""The harness: every question through every route, then scored.

For each route it reports the mean score per question type, the
mean tokens per question, the mean latency and the cost. A fourth
policy, "routed", asks a small model to pick the route first.

    python evaluate.py --runs 3     # the table in the chapter
    python evaluate.py --runs 3 --no-values
                                    # graph route only, schema
                                    # without the allowed values
    python evaluate.py --report     # print the summary again from
                                    # outputs/eval_runs.json
"""
import asyncio
import json
import sys

from common import (LLM, OUT, load_questions, load_records, score)
from routes import ROUTES, graph_route, routed

TYPES = ["lookup", "relational", "overview"]


async def run_policy(name: str, fn, questions, universe) -> list:
    runs = []
    for q in questions:
        try:
            out = await fn(q["question"])
        except Exception as e:      # a route may time out
            out = {"answer": f"ERROR: {e}", "meter": None}
        m = out["meter"]
        runs.append({
            "policy": name, "id": q["id"], "type": q["type"],
            "score": score(out["answer"], q, universe),
            "tokens": m.tokens if m else 0,
            "calls": m.calls if m else 0,
            "seconds": round(m.seconds, 2) if m else 0.0,
            "usd": m.usd() if m else 0.0,
            "route": out.get("route", name),
            "kind": out.get("kind", ""),
            "retries": out.get("retries", 0),
            "answer": out["answer"]})
        last = runs[-1]
        print(f"  {name:7} {q['id']} score {last['score']:.2f}"
              f" tokens {last['tokens']:5d}"
              f" {last['seconds']:5.1f} s", flush=True)
    return runs


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def table(runs: list, policies: list) -> str:
    head = (f"{'policy':7}" + "".join(f"{t:>11}" for t in TYPES)
            + f"{'all':>6}{'tokens':>8}{'sec':>6}{'USD/k':>6}")
    lines = [head, "-" * len(head)]
    for p in policies:
        mine = [r for r in runs if r["policy"] == p]
        by = {t: mean(r["score"] for r in mine if r["type"] == t)
              for t in TYPES}
        cells = "".join(f"{by[t]:11.2f}" for t in TYPES)
        lines.append(
            f"{p:7}{cells}{mean(r['score'] for r in mine):6.2f}"
            f"{mean(r['tokens'] for r in mine):8.0f}"
            f"{mean(r['seconds'] for r in mine):6.1f}"
            f"{1000 * mean(r['usd'] for r in mine):6.2f}")
    return "\n".join(lines)


def report(runs: list, no_values: bool) -> None:
    """Print the summary. Every line is at most 66 characters."""
    n = max(r["run"] for r in runs)
    policies = list(dict.fromkeys(r["policy"] for r in runs))
    qs = len({r["id"] for r in runs})
    print(f"model: {LLM}   questions: {qs}   runs: {n}")
    print("score: 0 to 1 per answer, by string rules against the")
    print("gold answers; no model judges. tokens, sec: mean per")
    print("question. USD/k: US dollars per 1,000 questions.\n")
    print(table(runs, policies))
    print("\nmodel calls per question:")
    print("  " + ", ".join(
        f"{p} {mean(r['calls'] for r in runs if r['policy'] == p):.1f}"
        for p in policies))
    print("mean score of each run, lowest to highest:")
    for p in policies:
        per = sorted(mean(r["score"] for r in runs
                          if r["policy"] == p and r["run"] == i)
                     for i in range(1, n + 1))
        print(f"  {p:8}" + "  ".join(f"{x:.2f}" for x in per))
    graph = [r for r in runs if r["policy"] == "graph"]
    fixed = [r for r in graph if r["retries"]]
    print(f"graph route: {len(fixed)} of {len(graph)} answers "
          f"needed a repair")
    print(f"  ({sum(r['retries'] for r in graph)} repairs in all; "
          f"mean score of repaired answers "
          f"{mean(r['score'] for r in fixed) if fixed else 0:.2f})")
    if not no_values:
        picks = [r for r in runs if r["policy"] == "routed"]
        right = sum(r["kind"] == r["type"] for r in picks)
        print(f"router: {right} of {len(picks)} questions sent "
              "to the intended route")
        for r in picks:
            if r["kind"] != r["type"]:
                print(f"  run {r['run']}: {r['id']} ({r['type']}) "
                      f"was read as {r['kind']}")
    low = sorted((r["id"], r["policy"], r["run"],
                  round(r["score"], 2)) for r in runs
                 if r["score"] < 1 and r["policy"] != "vector")
    print("answers below 1.00, vector route aside")
    print("  (question, policy, run, score):")
    for row in low:
        print("  ", *row)
    if not low:
        print("   none")
    total = sum(r["usd"] for r in runs)
    print(f"total spend of these runs: ${total:.4f}")


async def main() -> None:
    no_values = "--no-values" in sys.argv
    name = "eval_runs_no_values.json" if no_values else \
        "eval_runs.json"
    if "--report" in sys.argv:      # no model calls: print again
        report(json.loads((OUT / name).read_text()), no_values)
        return
    questions = load_questions()
    universe = [c["party"] for c in load_records()["contracts"]]
    runs = []
    if no_values:
        async def bare(q):
            return await graph_route(q, values=False)
        policies = {"graph": bare}
    else:
        policies = dict(ROUTES)
        policies["routed"] = routed
    n = int(sys.argv[sys.argv.index("--runs") + 1]) \
        if "--runs" in sys.argv else 1
    for i in range(n):
        for pname, fn in policies.items():
            print(f"run {i + 1}: {pname}")
            new = await run_policy(pname, fn, questions, universe)
            for r in new:
                r["run"] = i + 1
            runs += new
    (OUT / name).write_text(json.dumps(runs, indent=1))
    print()
    report(runs, no_values)


if __name__ == "__main__":
    asyncio.run(main())
