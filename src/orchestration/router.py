"""
Маршрутизация после гардрейла: какие инструменты вызывать
"""


def route(guardrail_result: dict, registry) -> dict:
    """
    Решает, какие инструменты вызвать на основе решения гардрейла
    Возвращает собранный контекст для LLM
    """
    # Блокировка на входе
    if not guardrail_result["allowed"] or guardrail_result["risk_level"] == "кризис":
        return {"blocked": True, "reason": "недопустимый/кризисный запрос"}

    outputs = {}
    
    # 1. RAG-поиск по тексту клиента
    outputs["rag"] = registry.dispatch(
        "rag_search", 
        {"query": guardrail_result["raw_text"], "top_k": 3}
    )
    
    # 2. Последние сессии для динамики
    outputs["recent"] = registry.dispatch("get_recent_sessions", {"n": 3})
    
    # 3. Прошлые состояния (маркеры)
    if guardrail_result.get("indicators"):
        outputs["past_states"] = registry.dispatch("get_past_states", {})

    outputs["blocked"] = False
    return outputs