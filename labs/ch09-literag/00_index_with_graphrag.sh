#!/usr/bin/env bash
# Build the Microsoft GraphRAG index that LiteRAG reads. Run once.
# Needs OPENAI_API_KEY in the environment. Takes about 80 seconds.
set -euo pipefail
uv venv work/index-venv --python 3.12
uv pip install --python work/index-venv/bin/python \
    "graphrag==2.7.1" "pyarrow==19.0.1"
mkdir -p work/saffron/input
cp data/corpus/*.txt work/saffron/input/
work/index-venv/bin/graphrag init --root work/saffron
rm -f work/saffron/.env        # the key stays in the environment
cp data/graphrag_settings.yaml work/saffron/settings.yaml
work/index-venv/bin/graphrag index --root work/saffron
mkdir -p data/saffron_index
cp work/saffron/output/*.parquet data/saffron_index/
cp -r work/saffron/output/lancedb data/saffron_index/
