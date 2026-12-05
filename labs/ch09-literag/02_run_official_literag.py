"""Run the OFFICIAL LiteRAG engine (CLOUDLAB-URV/LiteRAG) on the Saffron index.

The engine talks to OpenAI through LiteLLM. Usage:
    python 02_run_official_literag.py ["your question"]
"""
import asyncio
import os
import sys

from literag import LiteRAG, LiteRAGConfig

QUESTION = ("Checkout cannot take payments because Ledger DB writes are "
            "failing. Who is the on-call lead to page, and which runbook "
            "applies?")


def make_engine(**overrides):
    cfg = LiteRAGConfig(
        data_dir="data/saffron_index",         # GraphRAG output folder
        api_key=os.environ["OPENAI_API_KEY"],  # from the environment
        use_litellm=True,
        litellm_base_url="https://api.openai.com/v1",
        llm_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        signal_amplification_factor=0.25,      # lambda, as in paper
        response_temperature=0.0,
        **overrides,
    )
    engine = LiteRAG(cfg)
    engine.initialize()
    return engine


async def show(question, label, **overrides):
    engine = make_engine(**overrides)
    res = await engine.aquery(question)
    print(f"=== {label}")
    print("anchors (Phase 1):")
    for a in res.anchors:
        src = "+".join(sorted(x.value for x in a.sources))
        print(f"  {a.score:.3f}  {a.entity_title:18s} {src}")
    print("expansion (Phase 2):")
    for sg in res.subgraphs:
        new = [t for t in sg.nodes if t != sg.anchor.entity_title]
        print(f"  from {sg.anchor.entity_title}: +{len(new)} nodes, "
              f"depth {sg.max_depth_reached}")
        for t in new:
            n = sg.nodes[t]
            print(f"    hop {n.depth}  R={n.relevance:.3f}  {t}")
    chains = [ln for ln in res.context.splitlines()
              if "is connected to" in ln]
    print(f"context: {len(res.ranked_entities)} entities, "
          f"{len(chains)} reasoning chains, "
          f"{res.context.count('[Direct Result]')} source chunks")
    for ln in chains[:3]:
        print("  " + ln.encode("ascii", "ignore").decode().strip()[:68])
    print("answer:", " ".join(res.answer.split())[:230])
    print(f"llm_calls={res.llm_calls}  prompt_tokens={res.prompt_tokens}  "
          f"completion_tokens={res.completion_tokens}  "
          f"latency={res.latency_ms / 1000:.2f}s\n")


async def main():
    question = sys.argv[1] if len(sys.argv) > 1 else QUESTION
    print("QUESTION:", question, "\n")
    await show(question, "paper thresholds (tau_base = 0.25)")
    await show(question, "recalibrated for OpenAI embeddings "
               "(tau_base = 0.10)", min_relevance_threshold=0.10)


if __name__ == "__main__":
    asyncio.run(main())
