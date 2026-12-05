"""Read graphrag's token metrics and print one line per run."""

import json
from pathlib import Path

import pandas as pd

from common import HERE, OUT, PRICE

WORK = HERE / "work"


def read_metrics(path: Path) -> dict:
    """One metrics file = one graphrag command; rows are per model."""
    chat_in = chat_out = embed = calls = counted = 0
    for line in path.read_text().splitlines():
        row = json.loads(line)["metrics"]
        if "embedding" in json.loads(line)["id"]:
            embed += row.get("prompt_tokens", 0)
        else:
            calls += row["successful_response_count"]
            counted += row.get("responses_with_tokens") or 0
            chat_in += row.get("prompt_tokens") or 0
            chat_out += row.get("completion_tokens") or 0
    dollars = (
        chat_in * PRICE["gpt-4o-mini"]["in"]
        + chat_out * PRICE["gpt-4o-mini"]["out"]
        + embed * PRICE["text-embedding-3-small"]["in"]
    ) / 1e6
    return {"chat_calls": calls, "chat_in": chat_in, "chat_out": chat_out,
            "chat_tokens": chat_in + chat_out, "embed_tokens": embed,
            "dollars": round(dollars, 6),
            # graphrag streams the final answer call of a query, and the
            # metrics writer does not count tokens of streamed replies
            "calls_counted": counted}


def count(root: Path, table: str) -> int:
    return len(pd.read_parquet(root / "output" / f"{table}.parquet"))


def main() -> None:
    result = {}
    for method in ("standard", "fast"):
        root = WORK / f"gr-{method}"
        files = sorted((root / "metrics").glob("*.jsonl"))
        result[f"index_{method}"] = read_metrics(files[0]) | {
            "entities": count(root, "entities"),
            "relationships": count(root, "relationships"),
            "communities": count(root, "communities"),
            "community_reports": count(root, "community_reports"),
        }
        if method == "standard":   # the two queries ran after the index
            result["query_global"] = read_metrics(files[1])
            result["query_local"] = read_metrics(files[2])
    (OUT / "eager_baseline.json").write_text(json.dumps(result, indent=2))

    print(f"{'run':<15} {'chat calls':>10} {'chat tokens':>12} "
          f"{'embed tokens':>13} {'cost':>9}")
    for name, row in result.items():
        missing = row["chat_calls"] - row["calls_counted"]
        print(f"{name:<15} {row['chat_calls']:>10} {row['chat_tokens']:>12} "
              f"{row['embed_tokens']:>13} ${row['dollars']:>8.4f}"
              + (" *" if missing else ""))
    print("* graphrag streams the final answer call of a query and reports "
          "no")
    print("  tokens for it, so these rows undercount (by 1 call each).")
    for method in ("standard", "fast"):
        row = result[f"index_{method}"]
        print(f"{method}: {row['entities']} entities, "
              f"{row['relationships']} relationships, "
              f"{row['community_reports']} community reports")


if __name__ == "__main__":
    main()
