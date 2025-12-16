import json
from typing import Iterable, Dict

def write_jsonl(path: str, records: Iterable[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
