"""Run one question through the graph agent and print every step.

    python one_question.py                 # the chapter's question
    python one_question.py "your question"
    python one_question.py --no-values     # schema without values
    python one_question.py --schema        # also print the schema
"""
import asyncio
import sys
import textwrap

from routes import graph_route

DEFAULT = ("Which counterparties owe Tessera Freight an indemnity "
           "that survives termination, in an agreement with a "
           "notice period shorter than 60 days?")


def show(text: str) -> None:
    """Print in ASCII, wrapped to 66 columns for the book."""
    text = text.encode("ascii", "backslashreplace").decode()
    for line in text.splitlines():
        pad = " " * (len(line) - len(line.lstrip()) + 4)
        print(textwrap.fill(line, 66, subsequent_indent=pad,
                            break_long_words=True) or "")


async def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    question = args[0] if args else DEFAULT
    values = "--no-values" not in sys.argv
    out = await graph_route(question, values=values)
    show("QUESTION: " + question)
    if "--schema" in sys.argv:
        from agent import describe
        from common import open_graph
        print("\n[schema handed to the model]")
        show(describe(open_graph(), values))
    for name, detail in out["trace"]:
        print(f"\n[{name}]")
        show(detail)
    m = out["meter"]
    print(f"\nrepairs: {out['retries']}   model calls: {m.calls}   "
          f"time: {m.seconds:.1f} s")
    print(f"tokens: {m.tokens_in} in, {m.tokens_out} out, "
          f"{m.embed_tokens} embedded")


if __name__ == "__main__":
    asyncio.run(main())
