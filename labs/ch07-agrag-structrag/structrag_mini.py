"""Chapter 7 lab, part 2: StructRAG's route -> structurize -> utilize
pipeline in miniature, on five short company reports.

Written for the book; it is not the official implementation. The paper's
router is a 7B model trained with DPO; ours is a zero-shot prompt to
gpt-4o-mini, which the paper shows is the weaker choice.
Needs OPENAI_API_KEY in the environment.
"""
import glob
import re
import textwrap
from openai import OpenAI

MODEL = "gpt-4o-mini"
client = OpenAI()
tokens = {"prompt": 0, "completion": 0, "calls": 0}

def llm(prompt):
    reply = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "user", "content": prompt}])
    tokens["prompt"] += reply.usage.prompt_tokens
    tokens["completion"] += reply.usage.completion_tokens
    tokens["calls"] += 1
    return reply.choices[0].message.content.strip()

STRUCTURES = {
    "table": "statistics, comparison or aggregation across items",
    "graph": "long chains of who-did-what-to-whom",
    "algorithm": "planning: ordered steps to carry out",
    "catalogue": "summarising a large collection under headings",
    "chunk": "a single fact found in one place",
}

def route(question, gist):
    menu = "\n".join(f"- {k}: {v}" for k, v in STRUCTURES.items())
    answer = llm(f"Structure types:\n{menu}\n\nDocuments (first lines):\n"
                 f"{gist}\n\nQuestion: {question}\n"
                 "Which ONE structure type fits best? Reply with its name.")
    return next((k for k in STRUCTURES if k in answer.lower()), "chunk")

def structurize(docs, s_type, question):
    if s_type == "chunk":
        return "\n\n".join(docs)
    parts = [llm(f"Rewrite the facts in this document that could help "
                 f"answer the question as a {s_type} (markdown, no "
                 f"commentary). Name the subject in every row or item.\n"
                 f"Question: {question}\n\n"
                 f"Document:\n{d}") for d in docs]
    return "\n\n".join(parts)

def utilize(structured, question):
    subs = llm(f"Break this question into at most 3 simpler sub-questions, "
               f"one per line.\nQuestion: {question}").splitlines()
    found = [llm(f"Knowledge:\n{structured}\n\nAnswer precisely, showing "
                 f"any arithmetic: {s}") for s in subs if s.strip()]
    notes = "\n".join(found)
    return llm(f"Sub-answers:\n{notes}\n\nUsing only these, answer in one "
               f"sentence: {question}")

def show(text):                    # squeeze table padding, wrap at 76
    for line in text.splitlines():
        line = re.sub(r"-{3,}", "---", re.sub(r" {2,}", " ", line))
        print(textwrap.fill(line, 76, subsequent_indent="    "))

if __name__ == "__main__":
    docs = [open(p).read().strip()
            for p in sorted(glob.glob("data/reports/*.txt"))]
    question = ("Which company grew its research spending fastest, in "
                "percentage terms, from 2022 to 2024?")
    gist = "\n".join(d.split(". ")[0] for d in docs)

    s_type = route(question, gist)
    print("router chose:", s_type)
    structured = structurize(docs, s_type, question)
    print("--- structured knowledge ---")
    show(structured)
    print("--- answer ---")
    show(utilize(structured, question))
    print("StructRAG-mini usage:", dict(tokens))

    tokens.update(prompt=0, completion=0, calls=0)
    flat = "\n\n".join(docs)
    print("--- baseline: all five reports in one prompt ---")
    show(llm(f"{flat}\n\nAnswer in one sentence: {question}"))
    print("baseline usage:", dict(tokens))
    print("ground truth: Dunmore Energy, 12 -> 19.5 million (+62.5%)")
