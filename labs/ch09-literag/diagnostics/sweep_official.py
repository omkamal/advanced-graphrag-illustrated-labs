import sys, json, asyncio, logging
sys.path.insert(0, '.')
import importlib
m = importlib.import_module('02_run_official_literag')
qs = json.load(open('data/questions.json'))
async def run():
    for tb, lam in [(0.25, 0.25), (0.15, 0.25), (0.10, 0.25), (0.10, 0.10), (0.05, 0.10)]:
        eng = m.make_engine(min_relevance_threshold=tb)
        eng.explorer.config.signal_amplification = lam
        tot = []
        for q in qs:
            anchors = eng.anchor_discovery.discover_anchors(q['question'])
            if not anchors: tot.append((0, 0, 0)); continue
            qe = eng.embedding_service.embed(q['question'])
            sgs = await eng.explorer.aexplore(anchors, qe)
            uniq = set(t for sg in sgs for t in sg.nodes)
            tot.append((len(anchors), len(uniq), max(sg.max_depth_reached for sg in sgs)))
        print(f"tau_base={tb} lambda={lam}: (anchors, unique nodes, max depth) per question:", tot)
asyncio.run(run())
