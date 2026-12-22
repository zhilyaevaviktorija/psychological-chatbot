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

from src.orchestration.logger import CallLogger
from src.orchestration.baseline import baseline_answer

# 1. Логируем успешный вызов
logger = CallLogger()
logger.log({
    "step": "orchestration",
    "topic": guardrail_result["topic"],
    "tools_called": [k for k in outputs.keys() if k != "blocked"],
    "latency_sec": round(latency, 2)
})
print(f"\nЛог сохранен в logs/calls.jsonl")

# 2. Запускаем Baseline (без RAG)
print("\n=== Baseline (без RAG) ===")
bl_answer, bl_latency = baseline_answer(guardrail_result["raw_text"])
print(f"Latency: {bl_latency:.2f} сек")
print("Ответ Baseline:")
print(bl_answer)