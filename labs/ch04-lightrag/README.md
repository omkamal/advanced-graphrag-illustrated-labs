# Chapter 4 lab: an incremental news chatbot (LightRAG)

Runs the full life cycle on five short fictional articles about the merger
of "Acme Corp" and "Beta Inc": build, ask, insert breaking news, ask again,
delete one article, ask a third time.

- Library: `lightrag-hku` 1.5.8 (PyPI, released 2026-11-23), MIT licence,
  https://github.com/HKUDS/LightRAG
- Models: `gpt-4o-mini` (extraction, keywords, answers),
  `text-embedding-3-small` (the default of `openai_embed`)
- Default file stores: JSON key-value files, nano-vectordb 0.0.4.3,
  NetworkX 3.7
- Python 3.12.3

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export OPENAI_API_KEY=...            # never written to a file
.venv/bin/python newsbot.py > outputs/newsbot-run.txt
.venv/bin/python newsbot.py --cache > outputs/newsbot-run-cache-on.txt
```

The second form leaves LightRAG's answer cache on (the library default).
The same question asked after an insert then returns the stored answer.

## Files

| File | What it is |
|---|---|
| `data/morning_news.json` | three articles, ids `am-1` to `am-3`, written for the book |
| `data/breaking_news.json` | two articles, ids `pm-1`, `pm-2` |
| `newsbot.py` | the whole lab; prints the graph and the token count after every step |
| `outputs/newsbot-run.txt` | console output, answer cache off; every number in the chapter comes from this file |
| `outputs/newsbot-run-cache-on.txt` | console output, answer cache on |
| `work/` | the LightRAG working directory and the library's log (git-ignored) |

## Cost

One run: 23 LLM calls, 36,217 prompt + 1,906 completion tokens, under
0.01 US dollars with `gpt-4o-mini`.

LLM output varies from run to run: the extracted entities and the wording of
the answers will differ. The chapter quotes the runs kept here.
