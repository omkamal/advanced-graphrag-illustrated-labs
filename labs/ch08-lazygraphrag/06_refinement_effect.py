"""Step 6 - does the wording of the refined query change the verdicts?

On different runs of 02_query.py the model refined our question in two
ways. They differ only in the examples named in the middle. Here we skip
the refinement call and run the same budgeted search three times with
each wording, so the wording is the only thing that changes.

Run:  python 06_refinement_effect.py
"""

import asyncio

import itk_query as qtd

from common import QUESTION
from lazy_itk import build_index, models

START = ("What factors are contributing to longer commutes in Port Alder "
         "this autumn, such as ")
END = (", and what measures is the city implementing to address these "
       "issues?")
REFINED = {
    "strike action": START + "repair work or strike action" + END,
    "driver shortages": START + "repair work or driver shortages" + END,
}


async def main() -> None:
    llm, embedder = models()
    articles, corpus, graph, embeddings, _ = await build_index(embedder)
    label = {a["id"]: a["relevant"] for a in articles}
    config = qtd.SearchConfig(
        relevance_test_budget=16, community_relevance_tests=2,
        relevance_test_batch_size=2, irrelevant_community_restart=3,
        adjacent_test_steps=0, analysis_update_interval=0,
    )
    for name, expanded in REFINED.items():
        print(f'refined query names "repair work or {name}"')
        for _ in range(3):
            result = await qtd.search(
                QUESTION, corpus, graph, embeddings, llm=llm,
                embedder=embedder, expanded_query=expanded, config=config,
            )
            trail = " ".join(
                corpus[t.chunk_id].source
                + ("+" if t.response == "Yes" else "-")
                for t in result.tests
            )
            found = [corpus[i].source for i in result.relevant_chunk_ids]
            ferry = sum(s.startswith("B") for s in found)
            print(f"  {trail}")
            print(f"    found {sum(label[s] for s in found)} of 20, "
                  f"ferry articles among them: {ferry}")


if __name__ == "__main__":
    asyncio.run(main())
