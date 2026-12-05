#!/usr/bin/env bash
# Chapter 3 lab, step 1: scaffold a GraphRAG workspace and build the index.
# Needs OPENAI_API_KEY in the environment. Nothing secret is written to disk.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=work/ragtest
rm -rf "$ROOT"

# 1. scaffold: settings.yaml, prompts/, .env, input/
.venv/bin/graphrag init --root "$ROOT" \
    --model gpt-4o-mini --embedding text-embedding-3-small
rm "$ROOT/.env"                       # we pass the key by environment
export GRAPHRAG_API_KEY="$OPENAI_API_KEY"

# 2. the corpus: nine short news items about one fictional drug maker
cp data/*.txt "$ROOT/input/"

# 3. one change to the defaults, so a tiny corpus still shows a hierarchy
sed -i 's/max_cluster_size: 10/max_cluster_size: 6/' "$ROOT/settings.yaml"
cp "$ROOT/settings.yaml" outputs/settings.yaml

# 4. build: TextUnits -> graph -> Leiden communities -> reports -> vectors
.venv/bin/graphrag index --root "$ROOT"
ls -1 "$ROOT/output"
