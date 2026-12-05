"""Shared helpers for the Chapter 8 lab (LazyGraphRAG).

The running example is a tiny synthetic newspaper archive, the Port Alder
Courier: 48 short articles in data/port_alder_courier.jsonl. Each article has
a hand-written label, relevant = true/false, for the one running question.
The labels are used only to score the search; no model ever sees them.
"""

from __future__ import annotations

import json
import os
import textwrap
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# NLTK refuses data folders that other accounts can write to, so the lab
# keeps its own private copy inside the virtual environment.
os.environ.setdefault("NLTK_DATA", str(HERE / ".venv" / "nltk_data"))

DATA = HERE / "data" / "port_alder_courier.jsonl"
OUT = HERE / "outputs"
CACHE = HERE / ".cache"
FIGS = HERE.parent.parent / "figures" / "ch08"

CHAT_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
QUESTION = (
    "Why are commutes in Port Alder taking longer this autumn, "
    "and what is the city doing about it?"
)

# OpenAI list prices in US dollars per million tokens, read on 2026-12-04.
PRICE = {
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
    "text-embedding-3-small": {"in": 0.02, "out": 0.0},
}


def show(text: str, indent: int = 4, width: int = 76) -> None:
    """Print text wrapped to a fixed width, so that output fits a page."""
    print(textwrap.fill(text, width=width, subsequent_indent=" " * indent))


def load_articles() -> list[dict]:
    with DATA.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Meter:
    """Adds up the token usage that itk_core reports, per named stage."""

    def __init__(self) -> None:
        self.stage = "setup"
        self.calls: dict[str, int] = defaultdict(int)
        self.tokens_in: dict[str, int] = defaultdict(int)
        self.tokens_out: dict[str, int] = defaultdict(int)
        self.dollars = 0.0

    def __call__(self, usage) -> None:  # an itk_core.usage.LLMUsage record
        key = f"{self.stage}/{usage.operation}"
        self.calls[key] += 1
        self.tokens_in[key] += usage.input_tokens or 0
        self.tokens_out[key] += usage.output_tokens or 0
        price = PRICE.get(usage.model, {"in": 0.0, "out": 0.0})
        self.dollars += (usage.input_tokens or 0) * price["in"] / 1e6
        self.dollars += (usage.output_tokens or 0) * price["out"] / 1e6

    def chat_tokens(self, stage: str | None = None) -> tuple[int, int]:
        keys = [k for k in self.calls if k.endswith("/chat")]
        if stage is not None:
            keys = [k for k in keys if k.startswith(stage + "/")]
        return (
            sum(self.tokens_in[k] for k in keys),
            sum(self.tokens_out[k] for k in keys),
        )

    def rows(self) -> list[tuple[str, int, int, int]]:
        return [
            (k, self.calls[k], self.tokens_in[k], self.tokens_out[k])
            for k in self.calls
        ]
