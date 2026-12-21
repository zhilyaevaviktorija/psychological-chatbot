from dataclasses import dataclass
from typing import List, Optional

@dataclass
class GuardrailResult:
    """
    Контракт между слоем восприятия и слоем оркестрации.
    Гардрейл обязан вернуть экземпляр этого класса.
    Оркестрация ожидает именно эти поля.
    """
    allowed: bool                    # допустим ли запрос
    topic: str                       # тема: "тревожность" | "отношения" | ...
    risk_level: str                  # "низкий" | "средний" | "высокий" | "кризис"
    indicators: List[str]            # извлеченные речевые маркеры динамики
    raw_text: str                    # нормализованный текст клиента
    confidence: float = 0.0          # уверенность классификатора (опционально)