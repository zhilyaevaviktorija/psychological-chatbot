"""
Реестр инструментов оркестрации
3 инструмента: rag_search, get_recent_sessions, get_past_states
"""

from src.orchestration.vector_store import FeedbackIndex


class ToolRegistry:
    def __init__(self, index: FeedbackIndex, all_feedbacks: list[dict]):
        self.index = index
        self.all_feedbacks = all_feedbacks

        self.tools = {
            "rag_search": {
                "description": "Поиск по дневнику клиента по смыслу запроса. Возвращает релевантные записи с маркерами динамики",
                "parameters": {"query": "str", "top_k": "int"},
                "fn": self.rag_search,
            },
            "get_recent_sessions": {
                "description": "Последние 3-5 дневниковых записей для оценки динамики",
                "parameters": {"n": "int"},
                "fn": self.get_recent_sessions,
            },
            "get_past_states": {
                "description": "Массив всех прошлых состояний и маркеров динамики с весами значимости",
                "parameters": {},
                "fn": self.get_past_states,
            },
        }

    def rag_search(self, query: str, top_k: int = 3):
        return self.index.search(query, k=top_k)

    def get_recent_sessions(self, n: int = 3):
        return self.all_feedbacks[-n:]

    def get_past_states(self):
        return [
            {
                "session_id": fb["session_id"],
                "markers": fb["markers"],
                "n_markers": fb["n_markers"],
            }
            for fb in self.all_feedbacks
        ]

    def dispatch(self, name: str, args: dict):
        """Вызов инструмента по имени"""
        if name not in self.tools:
            raise KeyError(f"неизвестный инструмент: {name}")
        return self.tools[name]["fn"](**args)

if __name__ == "__main__":
    from src.orchestration.vector_store import load_feedbacks, FeedbackIndex

    # Загружаем данные
    feedbacks = load_feedbacks()
    print(f"Загружено записей: {len(feedbacks)}")

    # Строим индекс
    index = FeedbackIndex(feedbacks)

    # Создаем реестр инструментов
    registry = ToolRegistry(index, feedbacks)

    # Тест 1: rag_search
    print("\n=== Тест 1: rag_search ===")
    results = registry.dispatch("rag_search", {"query": "раздражение", "top_k": 2})
    print(f"Найдено результатов: {len(results)}")
    for r in results:
        print(f"  session_id={r['session_id']} | score={r['score']:.3f} | markers={r['n_markers']}")

    # Тест 2: get_recent_sessions
    print("\n=== Тест 2: get_recent_sessions ===")
    recent = registry.dispatch("get_recent_sessions", {"n": 2})
    print(f"Последних записей: {len(recent)}")
    for fb in recent:
        print(f"  session_id={fb['session_id']} | n_markers={fb['n_markers']}")

    # Тест 3: get_past_states
    print("\n=== Тест 3: get_past_states ===")
    states = registry.dispatch("get_past_states", {})
    print(f"Всего записей с маркерами: {len(states)}")
    print(f"Пример: session_id={states[0]['session_id']}, markers={len(states[0]['markers'])} шт.")

    # Тест 4: ошибка при неизвестном инструменте
    print("\n=== Тест 4: проверка ошибки ===")
    try:
        registry.dispatch("unknown_tool", {})
    except KeyError as e:
        print(f"Ошибка корректно зафиксирована: {e}")