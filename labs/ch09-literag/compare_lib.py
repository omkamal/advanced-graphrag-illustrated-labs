"""Shared helpers for scripts 08 and 09: one generator, one judge."""
import json

from openai import OpenAI

MODEL = "gpt-4o-mini"
PRICE_IN, PRICE_OUT = 0.15 / 1e6, 0.60 / 1e6      # USD per token
client = OpenAI()
SYSTEM = ("Answer the question using only the context. Name the specific "
          "people, teams, services and runbooks involved. If the context "
          "does not contain the answer, say what is missing.")


def generate(context, question):
    r = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\n"
                                              f"Question: {question}"}])
    u = r.usage
    return r.choices[0].message.content, u.prompt_tokens, u.completion_tokens


def judge(question, reference, answer):
    prompt = (f"Question: {question}\nReference answer: {reference}\n"
              f"Candidate answer: {answer}\n\nScore the candidate from 0 to "
              "1 on correctness, completeness and relevance against the "
              'reference. Reply as JSON: {"correctness": x, '
              '"completeness": x, "relevance": x}')
    r = client.chat.completions.create(
        model=MODEL, temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}])
    s = json.loads(r.choices[0].message.content)
    return round(sum(s.values()) / 3, 3)
