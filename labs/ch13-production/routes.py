"""Three ways to answer a question, and a router that picks one.

vector  top-5 chunks by embedding similarity, one answer call
graph   the Text-to-Cypher agent of agent.py
sweep   every document in the prompt, one answer call
"""
import json

import numpy as np

from agent import ContractGraphAgent
from common import WORK, Meter, chat, embed, load_docs

ANSWER = """Answer the question from the context only. Be brief.
After each fact, cite the contract it comes from in square
brackets, like [TF-007]. If the context does not hold the answer,
say so."""

ROUTER = """Classify the question about a portfolio of contracts.
Reply with one word.
lookup: asks for one detail of one named agreement.
relational: asks which agreements or companies satisfy conditions,
  or needs facts from several documents to be joined.
overview: asks about the portfolio as a whole (how many, most
  common, the range, a breakdown)."""

ROUTE_FOR = {"lookup": "vector", "relational": "graph",
             "overview": "sweep"}


async def vector_route(question: str, k: int = 5) -> dict:
    m = Meter()
    chunks = json.loads((WORK / "chunks.json").read_text())
    vecs = np.load(WORK / "chunks.npy")
    q = embed(m, [question])[0]
    top = np.argsort(-(vecs @ q))[:k]
    context = "\n\n".join(chunks[i]["text"] for i in top)
    answer = chat(m, ANSWER,
                  f"Context:\n{context}\n\nQuestion: {question}")
    return {"answer": answer, "meter": m}


async def sweep_route(question: str) -> dict:
    m = Meter()
    context = "\n\n".join(load_docs().values())
    answer = chat(m, ANSWER,
                  f"Context:\n{context}\n\nQuestion: {question}")
    return {"answer": answer, "meter": m}


async def graph_route(question: str, values: bool = True) -> dict:
    agent = ContractGraphAgent(timeout=120, values=values)
    result = await agent.run(question=question)
    return {"answer": result["answer"], "meter": agent.meter,
            "retries": result["repairs"], "trace": agent.trace}


ROUTES = {"vector": vector_route, "graph": graph_route,
          "sweep": sweep_route}


def classify(question: str) -> tuple[str, Meter]:
    """One small model call decides the kind of question."""
    m = Meter()
    word = chat(m, ROUTER, question).lower().strip(" .")
    return (word if word in ROUTE_FOR else "relational"), m


async def routed(question: str) -> dict:
    kind, m = classify(question)
    out = await ROUTES[ROUTE_FOR[kind]](question)
    out["meter"].add(m)         # the router's call is on the bill
    out["kind"], out["route"] = kind, ROUTE_FOR[kind]
    return out
