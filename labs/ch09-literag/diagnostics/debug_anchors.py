import os, sys, logging
sys.path.insert(0, '.')
import importlib
m = importlib.import_module('02_run_official_literag')
eng = m.make_engine()
ad = eng.anchor_discovery
gd = eng.graph_data
for q in [m.QUESTION, "The Checkout Service is failing at the payment step because a database write fails. Who is the on-call lead to page, and which runbook applies?"]:
    print('\nQ:', q[:70])
    sem = ad._semantic_match(q)
    print(' semantic top5:', [(gd.entities_by_id[i].title if i in gd.entities_by_id else i[:8], round(s,3)) for i,s in sem[:6]])
    print(' semantic keys are ids?', all(i in gd.entities_by_id for i,_ in sem), 'titles?', any(i in gd.entities for i,_ in sem))
    print(' exact:', sorted([(t,round(s,2)) for t,s in ad._keyword_exact_match(q)], key=lambda x:-x[1])[:8])
    print(' fuzzy:', sorted([(t,round(s,2)) for t,s in ad._keyword_fuzzy_match(q)], key=lambda x:-x[1])[:8])
    com = ad._community_match(q)
    print(' community n=',len(com), sorted([(t,round(s,2)) for t,s in com], key=lambda x:-x[1])[:6])
    anchors = ad.discover_anchors(q)
    print(' anchors:', [(a.entity_title, round(a.score,3), sorted(s.value for s in a.sources)) for a in anchors])
    if anchors:
        import numpy as np
        qe = eng.embedding_service.embed(q)
        sgs = eng.explorer.explore(anchors, qe)
        mx = max(a.score for a in anchors)
        print(' tau_dyn =', 0.25 + 0.25*mx)
        for sg in sgs:
            print('  ', sg.anchor.entity_title, [(t, round(n.relevance,3), n.depth, round(n.semantic_similarity,3)) for t,n in sg.nodes.items()])
        # cosine of query to all entities
        embs = eng.explorer.graph_explorer._entity_embeddings
        sims = sorted([(eng.embedding_service.similarity(qe, v), gd.entities_by_id[k].title if k in gd.entities_by_id else k) for k,v in embs.items()], reverse=True)
        print(' cosine query-entity: max %.3f median %.3f min %.3f' % (sims[0][0], sims[len(sims)//2][0], sims[-1][0]), sims[:5])
