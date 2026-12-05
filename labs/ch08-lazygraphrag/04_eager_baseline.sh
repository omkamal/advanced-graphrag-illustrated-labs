#!/usr/bin/env bash
# Step 4 - the bill we are trying to avoid.
# Index the same 48 articles with the official Microsoft graphrag package,
# once with the standard (LLM) method and once with the fast (NLP) method,
# then ask the running question. Token counts land in work/gr-*/metrics/.
#
# Needs its own environment (graphrag pins newer numpy/pandas/openai):
#   uv venv work/venv --python 3.12
#   uv pip install --python work/venv/bin/python -r requirements-eager.txt
set -euo pipefail
cd "$(dirname "$0")"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY first}"
export GRAPHRAG_API_KEY="$OPENAI_API_KEY"   # read from the env, never stored
GR="$PWD/work/venv/bin/graphrag"
Q="Why are commutes in Port Alder taking longer this autumn, and"
Q="$Q what is the city doing about it?"

rm -rf work/gr work/gr-standard work/gr-fast
"$GR" init --root work/gr --model gpt-4o-mini \
      --embedding text-embedding-3-small > /dev/null
rm -f work/gr/.env                           # we pass the key by env instead
.venv/bin/python 04_prepare_eager.py work/gr # one .txt per article + metrics
cp -r work/gr work/gr-standard
cp -r work/gr work/gr-fast

for method in standard fast; do
  echo "== graphrag index --method $method"
  ( cd "work/gr-$method"
    /usr/bin/time -f "index seconds: %e" \
      "$GR" index --root . --method "$method" > index.log 2>&1 || {
        tail -20 index.log; exit 1; }
    tail -1 index.log )
done

for mode in global local; do
  echo "== graphrag query --method $mode (standard index)"
  ( cd work/gr-standard
    /usr/bin/time -f "query seconds: %e" \
      "$GR" query --root . --method "$mode" "$Q" > "answer-$mode.txt" )
done

.venv/bin/python 04_collect_eager.py
