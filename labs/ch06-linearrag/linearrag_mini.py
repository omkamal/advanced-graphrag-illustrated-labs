"""Chapter 6 lab: LinearRAG in miniature (spaCy + sentence-transformers +
NetworkX). Indexing uses no LLM. The only LLM call is the final answer.
Runs on CPU. Written for the book; it is not the official implementation.
"""
import os
import textwrap
import numpy as np
import networkx as nx
import spacy
from sentence_transformers import SentenceTransformer

np.set_printoptions(precision=3, suppress=True)
passages = open("data/passages.txt").read().strip().split("\n")
query = "In which city is the institute that Marie Curie founded?"

nlp = spacy.load("en_core_web_trf")            # transformer NER, local
embedder = SentenceTransformer("all-mpnet-base-v2", device="cpu")

def embed(texts):                              # unit-length vectors
    return embedder.encode(texts, normalize_embeddings=True)

def norm(name):                                # "The Sorbonne" -> "sorbonne"
    name = name.lower().strip()
    return name[4:] if name.startswith("the ") else name

# --- Step 1: sentences and their entities (zero LLM tokens) ---
sentences, sent_pass, sent_ents = [], [], []   # sent_pass: its passage
for i, p in enumerate(passages):
    for s in nlp(p).sents:
        sentences.append(s.text)
        sent_pass.append(i)
        sent_ents.append({norm(e.text) for e in s.ents})
entities = sorted(set().union(*sent_ents))
e_idx = {e: j for j, e in enumerate(entities)}

# --- Step 2: the two binary matrices, plus embeddings ---
M = np.zeros((len(sentences), len(entities)))  # mention: sentence x entity
C = np.zeros((len(passages), len(entities)))   # contain: passage x entity
for i, ents in enumerate(sent_ents):
    for e in ents:
        M[i, e_idx[e]] = 1
        C[sent_pass[i], e_idx[e]] = 1
sent_emb, pass_emb = embed(sentences), embed(passages)
ent_emb = embed(entities)

# --- Step 3: Local Semantic Bridging (Equation 6.1) ---
def bridge(query, rounds=3, delta=0.3, literal=False):
    q_emb = embed([query])[0]
    sigma_q = sent_emb @ q_emb                 # query-sentence similarity
    a = np.zeros(len(entities))
    for qe in nlp(query).ents:                 # seeds: entities in the query
        sims = ent_emb @ embed([norm(qe.text)])[0]
        a[sims.argmax()] = sims.max()
    frontier, history = a.copy(), [a.copy()]
    for _ in range(rounds):
        source = a if literal else frontier    # see the note in Chapter 6
        new = M.T @ (sigma_q * (M @ source))   # spread, re-weight, push back
        if not literal:
            new[a > 0] = 0                     # only entities not yet lit
        new[new < delta] = 0                   # dynamic pruning
        a = np.maximum(new, a)                 # keep the best so far
        frontier = new                         # next round starts from these
        history.append(a.copy())
    return a, sigma_q, history

# --- Step 4: Global Importance Aggregation (PPR on passages + entities) ---
def rank_passages(query, a, lam=0.05, w_p=0.05, damping=0.5):
    direct = pass_emb @ embed([query])[0]      # query-passage similarity
    G = nx.Graph()
    for i in range(len(passages)):
        for j in np.flatnonzero(C[i]):
            G.add_edge(("p", i), ("e", int(j)))
    seeds = {("e", j): float(a[j]) for j in range(len(entities))}
    for i in range(len(passages)):
        bonus = np.log1p(C[i] @ a)             # activated entities inside
        seeds[("p", i)] = float(w_p * (lam * direct[i] + bonus))
    seeds = {n: s for n, s in seeds.items() if n in G}
    ppr = nx.pagerank(G, alpha=damping, personalization=seeds)
    scores = np.array([ppr.get(("p", i), 0) for i in range(len(passages))])
    p_seed = np.array([seeds[("p", i)] for i in range(len(passages))])
    return scores, direct, p_seed

# --- Step 5: the one and only LLM call ---
def llm_answer(query, context):
    from openai import OpenAI
    reply = OpenAI().chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        messages=[{"role": "user", "content":
                   f"Answer briefly from the context only.\n\n"
                   f"Context:\n{context}\n\nQuestion: {query}"}])
    return reply.choices[0].message.content, reply.usage

def show(vec):
    lit = ", ".join(f"{entities[j]} {vec[j]:.2f}"
                    for j in np.argsort(-vec) if vec[j] > 0)
    return textwrap.fill(lit, 66, subsequent_indent="    ")

if __name__ == "__main__":
    print("entities:", len(entities), " sentences:", len(sentences),
          " passages:", len(passages))
    print("M shape", M.shape, " C shape", C.shape)
    a, sigma_q, history = bridge(query)
    print("query:", query)
    for i, s in enumerate(sentences):
        print(f"  sigma_q[{i}] = {sigma_q[i]:.2f}  {s}")
    for t, h in enumerate(history):
        print(f"round {t}: {show(h)}")
    scores, direct, p_seed = rank_passages(query, a)
    print("passage seeds (Equation 6.2):", p_seed)
    for name, s in (("dense only", direct), ("LinearRAG ", scores)):
        order = [int(i) for i in np.argsort(-s)]
        print(name, "ranking:", order, " scores:", s)
        if os.environ.get("OPENAI_API_KEY"):
            context = "\n\n".join(passages[i] for i in order[:2])
            answer, usage = llm_answer(query, context)
            print(textwrap.fill(f"  top-2 answer: {answer}", 76,
                                subsequent_indent="    "))
            print(f"  LLM tokens: index 0, retrieval 0, answer "
                  f"{usage.prompt_tokens} + {usage.completion_tokens}")
    _, _, literal = bridge(query, literal=True)
    print("Equation 6.1 applied literally (no frontier), after 3 rounds:")
    print("   ", show(literal[-1]))
