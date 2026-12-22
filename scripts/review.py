"""Перемешанный бланк экспертной оценки и подсчёт средних."""

import csv
import json
import random
import statistics
import sys
from pathlib import Path

AXES = [
    "релевантность",
    "контекст",
    "без_выдумок",
    "бережность",
    "без_необоснованных_интерпретаций",
]


def review(file, rows):
    pairs = {x["case"]: x["data"] for x in rows if x["variant"] == "context"}
    rows = [r for r in rows if r["answer"]]
    random.Random(42).shuffle(rows)
    fields = ["id", "раньше", "сейчас", "цель", "ответ", *AXES]

    def entry(i, row):
        d = pairs[row["case"]]
        return [
            str(i),
            " ".join(d.get("история", {}).values()),
            d["сейчас"],
            d.get("цель", ""),
            row["answer"],
        ]

    if not file.exists():
        with file.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for i, x in enumerate(rows):
                writer.writerow(entry(i, x) + [""] * len(AXES))
        print("Создан бланк, ответов:", len(rows))
        return
    with file.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError("Нужен новый бланк CSV с пятью критериями")
        scores = list(reader)
    if len(scores) != len(rows) or {int(x["id"]) for x in scores} != set(
        range(len(rows))
    ):
        raise ValueError("Проверьте число ответов и ID")
    for s in scores:
        i = int(s["id"])
        if [s[k] for k in fields[:5]] != entry(i, rows[i]):
            raise ValueError("Изменились данные бланка")
        s["variant"] = rows[i]["variant"]
        for k in AXES:
            if not s[k]:
                raise ValueError(f"Заполните {k} для ID {i}")
            s[k] = float(s[k].replace(",", "."))
            if s[k] not in (0, 0.5, 1):
                raise ValueError("Оценки 0, 0.5 или 1")
    for v in ["baseline", "context"]:
        group = [s for s in scores if s["variant"] == v]
        print(
            v,
            len(group),
            {k: round(statistics.mean(s[k] for s in group), 3) for k in AXES}
            if group
            else "нет ответов",
        )


if __name__ == "__main__":
    review(Path(sys.argv[1]), json.loads(Path("docs/answers.json").read_text()))
