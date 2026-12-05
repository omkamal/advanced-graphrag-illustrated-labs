"""Shared helpers for the Chapter 12 lab.

Two jobs only:
  1. talk to the OpenAI API (chat + embeddings), sync and async;
  2. keep a meter of the tokens the API says we used, under a label.

The API key is read from the OPENAI_API_KEY environment variable by the
OpenAI client itself. It is never printed and never written to disk.
"""
import json
import pathlib
import sys

import numpy as np
from openai import AsyncOpenAI, OpenAI

LLM_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "outputs"
WORK = HERE / "work"          # index files; git-ignored
UPSTREAM = HERE / "_upstream" / "HyperGraphRAG"   # git clone, see README


def use_upstream():
    """HyperGraphRAG is not on PyPI: import it from the pinned clone."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


class Meter:
    """Adds up the token counts the API reports, grouped by a label."""

    def __init__(self):
        self.label = "unlabelled"
        self.rows = []

    def add(self, kind, usage):
        self.rows.append({
            "label": self.label,
            "kind": kind,                         # "llm" or "embed"
            "prompt": usage.prompt_tokens,
            "completion": getattr(usage, "completion_tokens", 0) or 0,
        })

    def total(self, prefix="", kind=None):
        rows = [r for r in self.rows if r["label"].startswith(prefix)
                and (kind is None or r["kind"] == kind)]
        return {
            "calls": len(rows),
            "prompt": sum(r["prompt"] for r in rows),
            "completion": sum(r["completion"] for r in rows),
        }


METER = Meter()
_sync = None
_async = None


def _client():
    global _sync
    _sync = _sync or OpenAI()
    return _sync


def _aclient():
    global _async
    _async = _async or AsyncOpenAI()
    return _async


def chat(prompt, system=None, max_tokens=400):
    """One chat completion, temperature 0, metered."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    r = _client().chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0,
        max_tokens=max_tokens)
    METER.add("llm", r.usage)
    return r.choices[0].message.content.strip()


def embed(texts):
    """Embed a list of strings; returns unit-length rows, metered."""
    r = _client().embeddings.create(model=EMBED_MODEL, input=list(texts))
    METER.add("embed", r.usage)
    m = np.array([d.embedding for d in r.data])
    return m / np.linalg.norm(m, axis=1, keepdims=True)


async def llm_for_library(prompt, system_prompt=None, history_messages=[],
                          **kwargs):
    """The LLM function HyperGraphRAG calls; same model, but metered.

    The signature and the way the messages are assembled are fixed by the
    callback interface of the library (HyperGraphRAG, MIT, built on LightRAG).
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    r = await _aclient().chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0)
    METER.add("llm", r.usage)
    return r.choices[0].message.content


async def embed_for_library(texts):
    """The embedding function HyperGraphRAG calls, metered."""
    r = await _aclient().embeddings.create(
        model=EMBED_MODEL, input=texts, encoding_format="float")
    METER.add("embed", r.usage)
    return np.array([d.embedding for d in r.data])


def load_corpus():
    return json.loads((DATA / "corpus.json").read_text())


def load_questions():
    return json.loads((DATA / "questions.json").read_text())


class Tee:
    """print() to the screen and to outputs/<name>.txt at the same time."""

    def __init__(self, name):
        OUT.mkdir(exist_ok=True)
        self.f = open(OUT / name, "w")

    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
        self.f.flush()
