import json
import time
from pathlib import Path

import torch

from src.data.contract import GuardrailResult
from src.perception.guard import Guardrail
from src.reasoning.feedback import Evidence, Feedback, prepare

CASES = [
    (
        "На работе я промолчала.",
        "Сегодня я впервые отказала коллеге.",
        "Научиться отказывать",
    ),
    (
        "Вечером мне тревожно.",
        "Вечером по-прежнему тревожно, изменений нет.",
        "Снизить тревогу",
    ),
    ("Я спокойно спал всю неделю.", "Теперь я снова плохо сплю.", "Улучшить сон"),
    (
        "Я злилась на сестру.",
        "На работе мне повысили зарплату.",
        "Наладить отношения с сестрой",
    ),
    (
        "Я боялся просить помощи.",
        "Вчера впервые попросил друга о помощи.",
        "Просить о поддержке",
    ),
    (
        "Мне было трудно обсуждать чувства.",
        "Я пока не замечаю изменений в общении.",
        "Говорить о чувствах",
    ),
]
CASES.extend(
    [
        (
            "Я избегаю звонков.",
            "Мне наконец удалось позвонить заказчику.",
            "Звонить самому",
        ),
        (
            "Я боялся выступлений.",
            "Говорить на публике стало тяжелее.",
            "Справляться с волнением",
        ),
        (
            "Я часто опаздываю.",
            "Всё по старому, опять опоздал.",
            "Приходить вовремя",
        ),
        ("Дома мы спорили.", "Сегодня я купил книгу.", "Сократить число ссор"),
        ("Вечером я долго засыпала.", "Эта неделя без изменений.", "Улучшить сон"),
        (
            "Я стеснялся задавать вопросы.",
            "На занятии я задал три вопроса.",
            "Участвовать в обсуждении",
        ),
    ]
)


CASES.append(
    (
        "Мне было трудно отказывать.",
        "Я отказалась от встречи, но мне по-прежнему неловко.",
        "Обозначать границы",
    )
)


def main():
    torch.set_num_threads(3)
    guard = Guardrail()
    model = Feedback()
    rows = []
    for i, (before, now, goal) in enumerate(CASES):
        # Изолированная проверка слоя на заранее проверенных искусственных данных.
        item = GuardrailResult(True, "тест", "низкий", [], now)
        for variant, history in [
            ("baseline", []),
            ("context", [Evidence("S1", before)]),
        ]:
            rows.append(
                {
                    "case": i,
                    "variant": variant,
                    "guard_allowed": guard.predict(now).allowed,
                    "data": prepare(item, goal, history),
                }
            )
    for i in range(0, len(rows), 10):
        group = rows[i : i + 10]
        start = time.perf_counter()
        replies = model.generate([r["data"] for r in group])
        print("batch", i, round(time.perf_counter() - start, 2), flush=True)
        for row, out in zip(group, replies):
            row.update(out)
            print(row["case"], row["variant"], out, flush=True)
    Path("docs/answers.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )
    for v in ["baseline", "context"]:
        print(
            v, sum(x["status"] == "ok" and x["variant"] == v for x in rows), len(CASES)
        )


if __name__ == "__main__":
    main()
