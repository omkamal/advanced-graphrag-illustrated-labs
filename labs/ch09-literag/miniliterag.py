"""miniliterag: the BOOK'S from-scratch reading of the LiteRAG paper.

This is NOT the official code. It follows Equations 1-8 of the paper
(arXiv:2609.10239) as literally as possible, on NetworkX + NumPy, so each
mechanism can be printed and poked. Where the paper leaves a detail open,
the choice made here is marked "book's choice".
"""
import difflib
import json
import os
import re
from collections import deque
from dataclasses import dataclass

import networkx as nx
import numpy as np

# Hyperparameters: Table 6 of the paper (Appendix D).
K_POOL, TAU_ANCHOR = 8, 0.30                      # Phase 1
ALPHA, BETA_EXACT, BETA_FUZZY, GAMMA = 0.40, 0.30, 0.15, 0.15
K_MAX, N_MAX = 3, 50                              # Phase 2
TAU_BASE, LAMBDA, DECAY = 0.25, 0.25, 0.70
DELTA, KAPPA = 0.05, 0.80
RHO = (0.30, 0.25, 0.25, 0.20)                    # Phase 3
ANCHOR_BONUS = 1.5                                # value used in the code

# Book's choice: the thresholds above were tuned on gemini-embedding-001,
# whose cosines sit much higher than text-embedding-3-small's. We map our
# cosines onto that scale by matching two measured quantiles (script 10).
CAL_FROM, CAL_TO = (0.283, 0.868), (0.584, 0.863)


def calibrate(cos):
    (a0, a1), (b0, b1) = CAL_FROM, CAL_TO
    return float(np.clip(b0 + (cos - a0) * (b1 - b0) / (a1 - a0), 0, 1))


def unit(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Embedder:
    """OpenAI embeddings with a small on-disk cache (data/query_cache.json)."""

    def __init__(self, path="data/query_cache.json",
                 model="text-embedding-3-small"):
        self.path, self.model = path, model
        self.cache = json.load(open(path)) if os.path.exists(path) else {}

    def __call__(self, text):
        if text not in self.cache:
            from openai import OpenAI          # key comes from the env
            out = OpenAI().embeddings.create(model=self.model, input=text)
            self.cache[text] = [round(x, 6) for x in out.data[0].embedding]
            json.dump(self.cache, open(self.path, "w"))
        return unit(self.cache[text])


@dataclass
class Hit:
    """One node admitted during expansion from one anchor."""
    title: str
    depth: int
    relevance: float
    parent: str = ""


class MiniLiteRAG:
    def __init__(self, graph="data/saffron_graph.json",
                 vectors="data/saffron_vectors.npz", embed=None):
        data = json.load(open(graph))
        z = np.load(vectors)
        self.G = nx.Graph()
        for e in data["entities"]:
            self.G.add_node(e["title"], **e)
        for e in data["edges"]:
            self.G.add_edge(e["source"], e["target"], **e)
        self.titles = [str(t) for t in z["entity_titles"]]
        self.E = unit(z["entity"])                       # entity vectors
        self.C = dict(zip(z["community_ids"].tolist(), unit(z["community"])))
        self.chunks = [c["text"] for c in data["chunks"]]
        self.T = unit(z["chunk"])                        # chunk vectors
        self.embed = embed or Embedder()
        pr = nx.pagerank(self.G, weight="weight")
        bc = nx.betweenness_centrality(self.G)
        top = lambda d: {k: v / max(d.values()) for k, v in d.items()}
        pr, bc = top(pr), top(bc)                        # book's choice
        self.s_str = {n: 0.5 * pr[n] + 0.5 * bc[n] for n in self.G}

    # ---- signals ---------------------------------------------------------
    def sem(self, q):
        """S_sem(q, v) for every entity, on the calibrated 0..1 scale."""
        return {t: calibrate(c) for t, c in zip(self.titles, self.E @ q)}

    def lex(self, query, title):
        """S_lex in [0, 1]: exact part (0.30) plus fuzzy part (0.15)."""
        q, t = tokens(query), tokens(title)
        exact = sum(w in q for w in t) / len(t)
        close = lambda w: max(difflib.SequenceMatcher(None, w, x).ratio()
                              for x in q) >= 0.8
        fuzzy = sum(close(w) for w in t) / len(t)
        return (BETA_EXACT * exact + BETA_FUZZY * fuzzy) / (BETA_EXACT
                                                            + BETA_FUZZY)

    def com(self, q, title):
        """S_com: query vs. the report of the node's community."""
        c = self.G.nodes[title]["community"]
        return calibrate(float(self.C[c] @ q)) if c in self.C else 0.0

    # ---- Phase 1: anchors (Eq. 1-2) -------------------------------------
    def anchors(self, query, semantic_only=False):
        q = self.embed(query)
        s = self.sem(q)
        pool = sorted(s, key=s.get, reverse=True)[:K_POOL]
        rows = []
        for v in pool:
            lx = 0.0 if semantic_only else self.lex(query, v)
            cm = 0.0 if semantic_only else self.com(q, v)
            beta = BETA_EXACT + BETA_FUZZY
            rows.append((v, s[v], lx, cm,
                         ALPHA * s[v] + beta * lx + GAMMA * cm))
        tau = ALPHA * 0.75 if semantic_only else TAU_ANCHOR
        return [r for r in rows if r[4] >= tau], rows, q

    # ---- Phase 2: expansion (Eq. 3-7) -----------------------------------
    @staticmethod
    def tau_dyn(anchor_rows):
        best = max(r[4] for r in anchor_rows)
        return min(1.0, TAU_BASE + LAMBDA * best)

    def p_hub(self, u, v, delta=DELTA, kappa=KAPPA):
        same = self.G.nodes[u]["community"] == self.G.nodes[v]["community"]
        omega = 1.0 - (kappa if same else 0.0)
        return 1.0 / (1.0 + delta * np.log1p(self.G.degree[v]) * omega)

    def expand(self, anchor, s, tau, delta=DELTA, fixed_hops=None):
        """BFS from one anchor: ({title: Hit}, pruned steps)."""
        kept = {anchor: Hit(anchor, 0, 1.0)}
        pruned, queue = [], deque([anchor])
        while queue and len(kept) < N_MAX:
            u = queue.popleft()
            k = kept[u].depth + 1
            if k > (fixed_hops or K_MAX):
                continue
            for v in self.G[u]:
                if v in kept:
                    continue
                r = s[v] * DECAY ** k * self.p_hub(u, v, delta)   # Eq. 4
                if fixed_hops or r >= tau:                         # Eq. 5
                    kept[v] = Hit(v, k, r, u)
                    queue.append(v)
                else:
                    pruned.append((u, v, k, r))
        return kept, pruned

    # ---- Phase 3: consensus ranking (Eq. 8) and chains ------------------
    def rank(self, runs, s, anchor_rows):
        score_of = {r[0]: min(1.0, r[4]) for r in anchor_rows}
        ranked = []
        for v in sorted({t for kept in runs.values() for t in kept}):
            hits = [kept[v] for kept in runs.values() if v in kept]
            i_rate = len(hits) / len(runs)
            prox = float(np.exp(-0.5 * np.mean([h.depth for h in hits])))
            cons = (RHO[0] * i_rate + RHO[1] * s[v] + RHO[2] * prox
                    + RHO[3] * self.s_str[v])
            rel = np.mean([score_of[v] if h.depth == 0 else h.relevance
                           for h in hits])
            cons *= rel * (ANCHOR_BONUS if v in score_of else 1.0)
            ranked.append((v, float(cons), i_rate, prox))
        return sorted(ranked, key=lambda r: -r[1])

    def chains(self, ranked, top=50):
        keep = [r[0] for r in ranked[:top]]
        out = []
        for i, a in enumerate(keep):
            for b in keep[i + 1:]:
                if self.G.has_edge(a, b):
                    d = self.G[a][b]["description"]
                    out.append(f"{a} --[{d}]--> {b}")
        return out

    def raw_subgraph(self, ranked):
        """The 'raw lists of entities and relationships' of the ablation."""
        keep = [r[0] for r in ranked]
        ents = [f"{t}: {self.G.nodes[t]['description']}" for t in keep]
        rels = [f"{a} | {b} | {d['description']}"
                for a, b, d in self.G.edges(data=True)
                if a in keep and b in keep]
        return ents + rels

    def top_chunks(self, q, k):
        order = np.argsort(-(self.T @ q))[:k]
        return [self.chunks[i] for i in order]

    # ---- the whole pipeline ---------------------------------------------
    def retrieve(self, query, delta=DELTA, fixed_hops=None,
                 semantic_only=False, raw=False, evidence=1, top=10):
        anchors, rows, q = self.anchors(query, semantic_only)
        if not anchors:                      # nothing cleared tau_anchor
            anchors = [max(rows, key=lambda r: r[4])]
        s, tau = self.sem(q), self.tau_dyn(anchors)
        runs = {a[0]: self.expand(a[0], s, tau, delta, fixed_hops)[0]
                for a in anchors}
        ranked = self.rank(runs, s, anchors)
        if raw:
            body = ["[Entities and relationships]"] + self.raw_subgraph(ranked)
        else:
            defs = [f"{t}: {self.G.nodes[t]['description']}"
                    for t, *_ in ranked[:top]]
            body = (["[Reasoning chains]"] + self.chains(ranked)
                    + ["[Entity definitions]"] + defs)
        ev = ["[Source text]"] + self.top_chunks(q, evidence) if evidence else []
        return {"anchors": anchors, "tau": tau, "runs": runs,
                "ranked": ranked, "context": "\n".join(ev + body)}
