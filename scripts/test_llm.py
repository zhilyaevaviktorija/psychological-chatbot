from src.orchestration.vector_store import load_feedbacks, FeedbackIndex
from src.orchestration.tools import ToolRegistry
from src.orchestration.router import route
from src.reasoning.prompts import SYSTEM_PROMPT, build_user_prompt
from src.reasoning.llm import generate

print("=== Загрузка данных ===")
feedbacks = load_feedbacks()
index = FeedbackIndex(feedbacks)
registry = ToolRegistry(index, feedbacks)

print("=== Заглушка гардрейла ===")
guardrail_result = {
    "allowed": True,
    "topic": "раздражение",
    "risk_level": "средний",
    "indicators": ["раздражение", "страх"],
    "raw_text": "Обычно я раздражаюсь и начинаю предъявлять претензии."
                "А вчера впервые заметил под раздражением страх",
    "confidence": 0.92,
}

print("=== Маршрутизация ===")
outputs = route(guardrail_result, registry)

print("=== Сборка промпта и генерация ===")
user_prompt = build_user_prompt(guardrail_result, outputs)
answer, latency = generate(SYSTEM_PROMPT, user_prompt)

print(f"Latency: {latency:.2f} сек\n")
print("Ответ LLM:")
print(answer)