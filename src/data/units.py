"""Локальный импорт разметки без новых клинических меток."""

import json
import sys

from openpyxl import load_workbook

IM = {
    "Action IM": 0.4,
    "Reflection IM": 0.4,
    "Protest IM": 0.4,
    "Reconceptualization IM": 0.8,
    "Performing change IM": 1.0,
}


def weight(apes, tags, previous=None, goal=None):
    if not 0 <= apes <= 7 or not tags:
        raise ValueError("Проверьте APES и разметку")
    marks = {t.strip() for t in tags.split(",")}
    if any(t.endswith(" IM") and t not in IM for t in marks):
        raise ValueError("Неизвестный тип IM")
    base = 0.6 * apes / 7 + 0.4 * max(IM.get(t, 0) for t in marks)
    context = None
    if previous is not None and goal is not None:
        if not (0 <= previous <= 7 and 0 <= goal <= 1):
            raise ValueError("Недопустимый контекст")
        context = 0.6 * base + 0.2 * abs(apes - previous) / 7 + 0.2 * goal
    return base, context


def units(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].values
        headers = [str(x).strip() for x in next(rows)]
        for row in rows:
            d = dict(zip(headers, row))
            if not d["unit_of_dynamic"]:
                continue
            base, _ = weight(d["APES_mark"], d["markup_IM"])
            yield {
                k: d[k]
                for k in (
                    "text_id",
                    "text_category",
                    "unit_of_dynamic",
                    "context",
                    "markup_IM",
                    "APES_mark",
                )
            } | {"weight_base": base, "weight_context": d.get("weight_context")}
    finally:
        book.close()


if __name__ == "__main__":
    data = list(units(sys.argv[1]))
    print(
        json.dumps(
            {
                "units": len(data),
                "with_IM": sum(" IM" in x["markup_IM"] for x in data),
                "mean_weight": sum(x["weight_base"] for x in data) / len(data),
            },
            indent=2,
        )
    )
