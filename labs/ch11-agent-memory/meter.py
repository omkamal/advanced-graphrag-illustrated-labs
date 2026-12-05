"""Count OpenAI tokens the same way for every library in this lab.

Graphiti has its own token tracker, Mem0 has none, and neither counts
embedding or reranker calls. So this module wraps the OpenAI SDK methods
both libraries end up calling and adds up the `usage` block of every
response, split by phase ("write" or "query") and by kind of call.

Usage:
    import meter
    meter.install()
    with meter.phase("write"):
        ...            # any OpenAI call made in here is counted as "write"
    print(meter.snapshot())
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import threading
from collections import defaultdict

_lock = threading.Lock()
_phase = "setup"
_totals: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
_installed = False


def _record(kind: str, usage) -> None:
    if usage is None:
        return
    inp = getattr(usage, "input_tokens", None)
    if inp is None:
        inp = getattr(usage, "prompt_tokens", 0) or 0
    out = getattr(usage, "output_tokens", None)
    if out is None:
        out = getattr(usage, "completion_tokens", 0) or 0
    with _lock:
        bucket = _totals[_phase][kind]
        bucket["calls"] += 1
        bucket["input_tokens"] += int(inp)
        bucket["output_tokens"] += int(out)


def _wrap(cls, name: str, kind: str) -> None:
    original = getattr(cls, name)

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if inspect.isawaitable(result):          # the async clients
            async def waiter():
                response = await result
                _record(kind, getattr(response, "usage", None))
                return response
            return waiter()
        _record(kind, getattr(result, "usage", None))
        return result

    setattr(cls, name, wrapper)


def install() -> None:
    """Patch the OpenAI SDK once. Safe to call more than once."""
    global _installed
    if _installed:
        return
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.resources.embeddings import AsyncEmbeddings, Embeddings
    from openai.resources.responses import AsyncResponses, Responses

    for cls in (Completions, AsyncCompletions):
        _wrap(cls, "create", "llm")
        _wrap(cls, "parse", "llm")
    for cls in (Responses, AsyncResponses):
        _wrap(cls, "create", "llm")
        _wrap(cls, "parse", "llm")
    for cls in (Embeddings, AsyncEmbeddings):
        _wrap(cls, "create", "embedding")
    _installed = True


@contextlib.contextmanager
def phase(name: str):
    """Tag every OpenAI call made inside the block with a phase name."""
    global _phase
    previous, _phase = _phase, name
    try:
        yield
    finally:
        _phase = previous


def snapshot() -> dict:
    """Totals so far: {phase: {kind: {calls, input_tokens, output_tokens}}}."""
    with _lock:
        return {p: {k: dict(v) for k, v in kinds.items()}
                for p, kinds in _totals.items()}


def reset() -> None:
    with _lock:
        _totals.clear()


def line(phase_name: str) -> str:
    """One printable line for a phase, e.g. for the lab's output files."""
    kinds = snapshot().get(phase_name, {})
    llm = kinds.get("llm", {})
    emb = kinds.get("embedding", {})
    return (f"{phase_name:>6}: llm calls={llm.get('calls', 0):>3} "
            f"in={llm.get('input_tokens', 0):>6} "
            f"out={llm.get('output_tokens', 0):>5} | "
            f"embedding calls={emb.get('calls', 0):>3} "
            f"tokens={emb.get('input_tokens', 0):>5}")
