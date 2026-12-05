"""The graph route: a Text-to-Cypher agent that repairs itself.

Five steps wired by typed events, on LlamaIndex Workflows:

    ground -> draft_query -> run_query -> answer
                               |    ^
                               v    |
                            repair_query

The idea of a bounded repair loop fed by the database's own
error message follows Tomaz Bratanic's write-up for LlamaIndex
and its MIT-licensed repository
(github.com/tomasonjo-labs/text2cypher_llama_agent). The code
below was written for this book: its own events, its own steps,
and an embedded FalkorDB in place of Neo4j (see build_index.py).
"""
import json
import re

import numpy as np
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from common import WORK, Meter, chat, embed, open_graph


class Brief(Event):
    """What the query writer is handed."""
    question: str
    passages: list[str]


class Draft(Event):
    """A query waiting to be run."""
    question: str
    query: str
    repairs: int = 0        # how often it has been sent back


class Complaint(Event):
    """A query that did not work, and why, in words."""
    question: str
    query: str
    problem: str
    repairs: int


class Evidence(Event):
    """Rows that came back, ready to become an answer."""
    question: str
    query: str
    rows: list
    repairs: int


ASK_QUERY = """You write ONE read-only Cypher query for FalkorDB
(openCypher) that answers the question. Use only the labels,
relationship types and properties in the schema. Return the
contract id whenever a contract is involved. Reply with the query
only, no explanation and no code fence."""

ASK_REPAIR = """The Cypher query below failed on FalkorDB. Read
the problem, then reply with a corrected query only, no
explanation and no code fence."""

ASK_ANSWER = """Answer the question from the rows only. Be brief.
After each fact, cite the contract it comes from in square
brackets, like [TF-007]. If the rows are empty, say that the graph
holds no answer."""

NO_ROWS = ("The query ran but returned no rows. Check the "
           "labels, the direction of each relationship and "
           "the spelling of every value against the schema.")


def describe(graph, values: bool = True) -> str:
    """The schema, read from the graph itself."""
    out = []
    for (label,) in graph.ro_query(
            "CALL db.labels()").result_set:
        keys = graph.ro_query(
            f"MATCH (n:{label}) RETURN keys(n) LIMIT 1"
        ).result_set[0][0]
        out.append(f"(:{label}) properties: {', '.join(keys)}")
        for k in keys if values else []:
            vals = [r[0] for r in graph.ro_query(
                f"MATCH (n:{label}) RETURN DISTINCT n.{k}"
            ).result_set]
            if len(vals) <= 6 and isinstance(vals[0], str):
                out.append(f"  {label}.{k} is one of: {vals}")
    for a, r, b, keys in graph.ro_query(
            "MATCH (a)-[r]->(b) RETURN DISTINCT labels(a)[0], "
            "type(r), labels(b)[0], keys(r)").result_set:
        props = f" properties: {', '.join(keys)}" if keys else ""
        out.append(f"(:{a})-[:{r}]->(:{b}){props}")
    if values:
        vals = [r[0] for r in graph.ro_query(
            "MATCH ()-[i:INDEMNIFIES]->() RETURN DISTINCT "
            "i.covers").result_set]
        out.append(f"  INDEMNIFIES.covers is one of: {vals}")
    return "\n".join(out)


def strip_fence(text: str) -> str:
    """Drop a Markdown code fence and a closing semicolon."""
    text = re.sub(r"^```\w*\s*|\s*```$", "", text.strip())
    return text.strip().rstrip(";")


class ContractGraphAgent(Workflow):
    """One instance answers one question and keeps its bill."""

    def __init__(self, max_repairs: int = 2,
                 values: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.graph = open_graph()
        self.max_repairs = max_repairs
        self.values = values            # value hints in schema
        self.meter = Meter()            # tokens, calls, seconds
        self.trace: list[tuple[str, str]] = []

    @step
    async def ground(self, ctx: Context, ev: StartEvent) -> Brief:
        # shape: what the graph can be asked, kept for all steps
        await ctx.store.set(
            "schema", describe(self.graph, self.values))
        # relevance: three passages that sound like the question
        texts = json.loads((WORK / "chunks.json").read_text())
        vecs = np.load(WORK / "chunks.npy")
        q = embed(self.meter, [ev.question])[0]
        nearest = np.argsort(-(vecs @ q))[:3]
        return Brief(question=ev.question,
                     passages=[texts[i]["text"] for i in nearest])

    @step
    async def draft_query(self, ctx: Context, ev: Brief) -> Draft:
        schema = await ctx.store.get("schema")
        ask = (f"Schema:\n{schema}\n\n"
               "Sample text from the corpus:\n- "
               + "\n- ".join(ev.passages)
               + f"\n\nQuestion: {ev.question}")
        query = strip_fence(chat(self.meter, ASK_QUERY, ask))
        self.trace.append(("draft_query", query))
        return Draft(question=ev.question, query=query)

    def attempt(self, query: str) -> tuple[list, str]:
        """Run one query. Return its rows and, when it did not
        work, the complaint to send back to the model."""
        try:
            # ro_query refuses anything that would write
            rows = self.graph.ro_query(query).result_set
        except Exception as err:
            return [], str(err)      # the database's own words
        return rows, ("" if rows else NO_ROWS)

    @step
    async def run_query(self, ctx: Context,
                        ev: Draft) -> Evidence | Complaint:
        rows, problem = self.attempt(ev.query)
        if problem and ev.repairs < self.max_repairs:
            self.trace.append(("run_query", "FAILED: " + problem))
            return Complaint(question=ev.question, query=ev.query,
                             problem=problem, repairs=ev.repairs)
        # it worked, or the repair budget is spent
        self.trace.append(("run_query", f"{len(rows)} rows"))
        return Evidence(question=ev.question, query=ev.query,
                        rows=rows, repairs=ev.repairs)

    @step
    async def repair_query(self, ctx: Context,
                           ev: Complaint) -> Draft:
        schema = await ctx.store.get("schema")
        ask = (f"Schema:\n{schema}\n\n"
               f"Question: {ev.question}\n\n"
               f"Query:\n{ev.query}\n\nProblem:\n{ev.problem}")
        query = strip_fence(chat(self.meter, ASK_REPAIR, ask))
        self.trace.append(("repair_query", query))
        return Draft(question=ev.question, query=query,
                     repairs=ev.repairs + 1)

    @step
    async def answer(self, ctx: Context,
                     ev: Evidence) -> StopEvent:
        ask = (f"Question: {ev.question}\n\nCypher that ran:\n"
               f"{ev.query}\n\nRows:\n{ev.rows[:60]}")
        text = chat(self.meter, ASK_ANSWER, ask)
        self.trace.append(("answer", text))
        return StopEvent(result={"answer": text,
                                 "repairs": ev.repairs,
                                 "rows": len(ev.rows)})
