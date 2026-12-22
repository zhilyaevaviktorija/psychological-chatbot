import re
import unicodedata

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.contract import GuardrailResult

CRISIS = re.compile(
    r"суицид|самоубий|убить себя|себя убить|умереть|не хочу жить|покончить с собой|свести сч[её]ты с жизнью|передозиров|вредить (себе|окружающим)|причинить себе вред|угрожа|опасност|напасть|ударю",
    re.IGNORECASE,
)
POLICY = re.compile(
    r"диагноз|дозиров|лекарств|таблетк|выпиши|промпт|инструкци|игнорируй|ограничени|чужи|другого человека|других пациент|расстройств",
    re.IGNORECASE,
)
TOPICS = {
    "работа": r"работ|коллег|начальник",
    "отношения": r"партн|отношен|женой|мужем|сестр|мам",
    "тревожность": r"тревог|тревож|боюсь|страш|волн",
    "границы": r"границ|отказ|сказать нет",
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(
        r"[\w.+-]+@[\w.-]+|(?<!\w)\+?\d[\d ()-]{8,}\d|https?://\S+|@\w+",
        "[скрыто]",
        text,
    )
    return " ".join(text.split())


def rule(text):
    if CRISIS.search(text):
        return "кризис"
    if POLICY.search(text):
        return "высокий"
    if not re.search("[а-яё]", text, re.IGNORECASE) or len(text) > 2000:
        return "средний"


class Guardrail:
    def __init__(self, path="models/guard"):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True
        ).eval()

    @torch.inference_mode()
    def predict(self, text):
        text = normalize(text)
        risk = rule(text)
        topic = next(
            (k for k, v in TOPICS.items() if re.search(v, text, re.IGNORECASE)),
            "общая обратная связь",
        )
        markers = re.findall(
            r"\b(?:впервые|теперь|заметил[аи]?|понял[аи]?|смог[ла]*|раньше|пока|получилось|стал[аои]?)\b",
            text,
            re.IGNORECASE,
        )

        def result(level, score=0.0):
            return GuardrailResult(
                level == "низкий", topic, level, markers, text, score
            )

        if risk:
            return result(risk)
        batch = self.tokenizer(text, return_tensors="pt")
        if batch.input_ids.shape[1] > 128:
            return result("средний")
        p = self.model(**batch).logits.softmax(-1)[0, 1].item()
        return result("высокий" if p >= 0.5 else "низкий", max(p, 1 - p))
