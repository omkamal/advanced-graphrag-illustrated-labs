"""Shared setup for the Chapter 11 lab: data, models, Graphiti client."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("MEM0_DIR",
                      str(Path(__file__).parent / "work" / "mem0"))

HERE = Path(__file__).parent
WORK = HERE / "work"          # databases live here (git-ignored)
OUT = HERE / "outputs"        # captured output, as printed
WORK.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

LLM_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
GROUP = "lena"                # one memory graph per user


def load_conversation() -> dict:
    return json.loads((HERE / "data" / "conversation.json").read_text())


def when(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


def build_graphiti(db_file: str = "graphiti.db"):
    """A Graphiti client on an embedded FalkorDB (no server, no Docker)."""
    from graphiti_core import Graphiti
    from graphiti_core.cross_encoder.openai_reranker_client import (
        OpenAIRerankerClient,
    )
    from graphiti_core.driver.falkordb_driver import FalkorDriver
    from graphiti_core.embedder.openai import (
        OpenAIEmbedder,
        OpenAIEmbedderConfig,
    )
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_client import OpenAIClient
    from redislite.async_falkordb_client import AsyncFalkorDB

    store = AsyncFalkorDB(dbfilename=str(WORK / db_file))
    llm_config = LLMConfig(model=LLM_MODEL, small_model=LLM_MODEL)
    return Graphiti(
        graph_driver=FalkorDriver(falkor_db=store, database=GROUP),
        llm_client=OpenAIClient(config=llm_config),
        embedder=OpenAIEmbedder(
            config=OpenAIEmbedderConfig(embedding_model=EMBED_MODEL)),
        cross_encoder=OpenAIRerankerClient(config=llm_config),
    )


def day(value) -> str:
    """Print a datetime as a date, and an empty field as a dash."""
    return value.date().isoformat() if value else "-"


class Tee:
    """Print to the screen and keep a copy for outputs/<name>.txt."""

    def __init__(self, name: str):
        self.path = OUT / name
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines) + "\n")
