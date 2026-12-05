"""Shared helpers: one metered OpenAI client, the corpus loader,
the embedded graph database and the scoring function.

The API key is read by the OpenAI client from the environment
variable OPENAI_API_KEY. It is never printed or written anywhere.
"""
import json
import os
import pathlib
import re
import time

import numpy as np
from openai import OpenAI

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
WORK = HERE / ".cache"          # git-ignored: index files, database
OUT = HERE / "outputs"
LLM = os.environ.get("CH13_LLM_MODEL", "gpt-6-luna")
EMB = "text-embedding-3-small"
# US dollars per million tokens, OpenAI price list of 2026-12-04
PRICE = {"gpt-6-luna": (0.10, 0.50), EMB: (0.02, 0.0)}

WORDS = dict(enumerate(
    "zero one two three four five six seven eight nine ten eleven "
    "twelve thirteen fourteen fifteen sixteen seventeen eighteen "
    "nineteen twenty".split()))
WORDS.update({30: "thirty", 45: "forty-five", 60: "sixty",
              90: "ninety", 120: "one hundred and twenty"})

_client = OpenAI()


class Meter:
    """Counts model calls, tokens and seconds for one piece of work."""

    def __init__(self) -> None:
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.embed_tokens = 0
        self.t0 = time.perf_counter()

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.t0

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out + self.embed_tokens

    def usd(self) -> float:
        pin, pout = PRICE.get(LLM, (0.0, 0.0))
        return (self.tokens_in * pin + self.tokens_out * pout
                + self.embed_tokens * PRICE[EMB][0]) / 1e6

    def add(self, other: "Meter") -> None:
        self.calls += other.calls
        self.tokens_in += other.tokens_in
        self.tokens_out += other.tokens_out
        self.embed_tokens += other.embed_tokens
        self.t0 = min(self.t0, other.t0)    # the clock, too


def chat(meter: Meter, system: str, user: str,
         json_mode: bool = False) -> str:
    """One chat completion; usage is added to the meter."""
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    r = _client.chat.completions.create(
        model=LLM,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        **kwargs)
    meter.calls += 1
    meter.tokens_in += r.usage.prompt_tokens
    meter.tokens_out += r.usage.completion_tokens
    return r.choices[0].message.content.strip()


def embed(meter: Meter, texts: list[str]) -> np.ndarray:
    """Unit-length embeddings, one row per text."""
    r = _client.embeddings.create(model=EMB, input=texts)
    meter.embed_tokens += r.usage.total_tokens
    m = np.array([d.embedding for d in r.data], dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def load_docs() -> dict[str, str]:
    """File stem -> text, for the 24 contracts and the memo."""
    files = sorted((DATA / "contracts").glob("*.txt"))
    return {p.stem: p.read_text() for p in files}


def open_graph():
    """The embedded FalkorDB graph (no server, no Docker)."""
    from redislite.falkordb_client import FalkorDB
    WORK.mkdir(exist_ok=True)
    db = FalkorDB(dbfilename=str(WORK / "contracts.db"))
    return db.select_graph("contracts")


def score(answer: str, q: dict, universe: list[str]) -> float:
    """Score one answer between 0 and 1 without a language model.

    any: 1 if a gold string appears.    all: share of gold strings
    that appear.    set: F1 between the names in the answer and the
    gold names, where a name is any member of `universe`.
    """
    text = re.sub(r"\s+", " ", answer.lower())
    gold = q["gold"]
    if q["check"] == "any":
        return float(any(_has(text, g) for g in gold))
    if q["check"] == "all":
        return sum(_has(text, g) for g in gold) / len(gold)
    said = {u for u in universe if u.lower() in text}
    hit = len(said & set(gold))
    if not said or not hit:
        return 0.0
    p, r = hit / len(said), hit / len(gold)
    return 2 * p * r / (p + r)


def _has(text: str, gold: str) -> bool:
    """`gold` is a phrase, `a|b` for alternatives, or `word:number`,
    meaning the number must stand within 40 characters of the word."""
    if "|" in gold:             # alternatives: any one will do
        return any(_has(text, g) for g in gold.split("|"))
    if ":" in gold:
        word, num = gold.split(":")
        pat = (rf"\b{word}\w*\b[^.\n]{{0,40}}?\b{num}\b"
               rf"|\b{num}\b[^.\n]{{0,40}}?\b{word}")
        return re.search(pat, text) is not None
    g = gold.lower()
    if g.isdigit():
        word = WORDS.get(int(g), g)
        pat = rf"(?<![\d,.]){g}(?![\d,])|\b{word}\b"
        return re.search(pat, text) is not None
    m = re.fullmatch(r"(\d+) (days|years)", g)
    if m:                       # "30 days" also as "thirty days"
        word = WORDS.get(int(m.group(1)), m.group(1))
        pat = rf"\b({m.group(1)}|{word})[ -]{m.group(2)[:-1]}"
        return re.search(pat, text) is not None
    return g in text


def load_questions() -> list[dict]:
    return json.loads((DATA / "questions.json").read_text())


def load_records() -> dict:
    return json.loads((DATA / "records.json").read_text())
