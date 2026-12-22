"""
Логирование вызовов оркестрации для метрик
"""
import json
import time
from pathlib import Path

class CallLogger:
    def __init__(self, path="logs/calls.jsonl"):
        Path(path).parent.mkdir(exist_ok=True)
        self.path = path

    def log(self, entry: dict):
        entry["ts"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict]:
        if not Path(self.path).exists():
            return []
        return [json.loads(line) for line in open(self.path, encoding="utf-8")]