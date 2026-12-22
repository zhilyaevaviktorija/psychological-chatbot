"""Ограниченная повторная генерация. Модель может выбирать лишь проверяемые формулировки."""

import re
from itertools import product


def alternatives(data):
    now = data["сейчас"].rstrip(".")
    history = list(data.get("история", {}).values())
    goal = data.get("цель", "").rstrip(".")
    start = [f"Вы пишете: «{now}».", f"Вы описываете это так: «{now}»."]
    middle = []
    if history:
        prev = history[-1].rstrip(".")
        middle = [
            f"Раньше вы писали: «{prev}».",
            f"В прошлом сообщении вы говорили: «{prev}».",
        ]
    elif goal:
        middle = [
            f"Вы обозначили свою цель так: «{goal}».",
            f"Ваша цель звучит так: «{goal}».",
        ]
    end = []
    if re.search(r"\bвпервые\b", now, re.IGNORECASE):
        end = [
            "Словом «впервые» вы отмечаете, что этот опыт для вас новый.",
            "Вы особо отмечаете новизну этого опыта словом «впервые».",
        ]
    elif re.search(r"\bно\b", now, re.IGNORECASE):
        end = [
            "В своём рассказе вы соединяете две стороны ситуации словом «но».",
            "Слово «но» в вашем сообщении подчёркивает контраст.",
        ]
    elif re.search(
        "без изменений|изменений нет|не замечаю изменений|по старому",
        now,
        re.IGNORECASE,
    ):
        end = [
            "Вы сами отмечаете, что пока перемен не замечаете.",
            "По вашим словам, ситуация пока остаётся прежней.",
        ]
    elif re.search(r"\bснова\b|\bопять\b", now, re.IGNORECASE):
        end = [
            "Вы отмечаете, что это уже случалось.",
            "В ваших словах звучит указание на повторение ситуации.",
        ]
    elif "удалось" in now.lower():
        end = ["Словом «удалось» вы отмечаете действие, которое получилось совершить."]
    elif history and goal:
        end = [
            f"Вы сформулировали цель так: «{goal}».",
            f"Ваша цель звучит так: «{goal}».",
        ]
    if not middle and not end:
        parts = re.split(r"[.!;]\s+|,\s+(?=хотя|и |при этом|а |потому)", now)
        if len(parts) >= 2:
            start = [f"Вы пишете: «{parts[0]}»."]
            middle = [f"И добавляете: «{parts[-1]}»."]
    if not middle:
        middle = end
        end = []
    if not end and not history:
        end = [
            "По одному сообщению пока трудно судить об изменениях.",
            "Для сравнения с прошлым пока мало информации.",
        ]
    return [" ".join(parts) for parts in product(start, middle, end)]


def prefix_filter(tokenizer, options, width):
    # Префиксное дерево строится заново по фактам конкретного клиента.
    trees = []
    eos = tokenizer.eos_token_id
    for choices in options:
        tree = {}
        for choice in choices:
            node = tree
            for token in tokenizer.encode(choice, add_special_tokens=False) + [eos]:
                node = node.setdefault(token, {})
        trees.append(tree)

    def allowed(i, ids):
        node = trees[i]
        for token in ids[width:].tolist():
            if token == eos:
                return [eos]
            node = node[token]
        return list(node) or [eos]

    return allowed
