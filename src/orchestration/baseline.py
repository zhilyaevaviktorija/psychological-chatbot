"""
Baseline: LLM без RAG и инструментов
Используется для сравнения качества ответа с полным пайплайном
"""
from src.reasoning.prompts import SYSTEM_PROMPT
from src.reasoning.llm import generate

def baseline_answer(user_text: str) -> str:
    prompt = f"Клиент после сессии написал: {user_text}\nДай краткое резюме динамики."
    answer, latency = generate(SYSTEM_PROMPT, prompt)
    return answer, latency