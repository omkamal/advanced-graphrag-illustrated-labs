"""Write the corpus as text files for graphrag and switch on token metrics."""

import sys
from pathlib import Path

from common import load_articles

root = Path(sys.argv[1])
(root / "input").mkdir(parents=True, exist_ok=True)
for article in load_articles():
    text = article["title"] + ". " + article["text"] + "\n"
    (root / "input" / f"{article['id']}.txt").write_text(text)

# Ask graphrag-llm to write per-model token counts to <root>/metrics/.
settings = root / "settings.yaml"
retry = "    retry:\n      type: exponential_backoff\n"
metrics = "    metrics:\n      writer: file\n      base_dir: metrics\n"
content = settings.read_text()
assert content.count(retry) == 2, "settings.yaml layout changed"
settings.write_text(content.replace(retry, retry + metrics))
print(f"wrote {len(list((root / 'input').glob('*.txt')))} input files")
