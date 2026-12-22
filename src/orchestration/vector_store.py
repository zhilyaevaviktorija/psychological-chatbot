"""
Векторный индекс дневниковых записей для RAG-поиска.
Модель: intfloat/multilingual-e5-small (рекомендовано для русского языка).
Ищет по полю 'text' (текст клиента), возвращает запись целиком
вместе с маркерами динамики и комментариями психолога.
"""

import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "intfloat/multilingual-e5-small"


def load_feedbacks(jsonl_path: str = "data/processed/feedback.jsonl") -> list[dict]:
    """Читает JSONL с дневниковыми записями."""
    feedbacks = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                feedbacks.append(json.loads(line))
    return feedbacks


class FeedbackIndex:
    """FAISS-индекс по текстам клиента. Поиск возвращает полные записи."""

    def __init__(self, feedbacks: list[dict]):
        self.feedbacks = feedbacks
        self.model = SentenceTransformer(EMBED_MODEL)

        # e5 требует префикс "passage: " при индексации
        texts = ["passage: " + fb["text"] for fb in feedbacks]
        emb = self.model.encode(texts, normalize_embeddings=True)

        self.dim = emb.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)  # inner product = косинус для нормализованных векторов
        self.index.add(emb.astype("float32"))

        print(f"Индекс построен: {len(feedbacks)} записей, dim={self.dim}")

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Поиск топ-k релевантных записей по запросу клиента."""
        # e5 требует префикс "query: " при поиске
        q = self.model.encode(["query: " + query], normalize_embeddings=True)
        scores, ids = self.index.search(q.astype("float32"), k)

        results = []
        for i, s in zip(ids[0], scores[0]):
            if i == -1:  # FAISS возвращает -1, если не хватило документов
                continue
            result = {**self.feedbacks[i], "score": float(s)}
            results.append(result)
        return results


if __name__ == "__main__":
    feedbacks = load_feedbacks()
    idx = FeedbackIndex(feedbacks)

    # Тестовый запрос на основе фраз клиента
    test_query = "раздражение"
    results = idx.search(test_query, k=3)

    print(f"\n🔍 Тестовый запрос: '{test_query}'")
    print(f"Найдено результатов: {len(results)}\n")
    for r in results:
        print(f"  session_id={r['session_id']} | score={r['score']:.3f}")
        print(f"  text: {r['text'][:120]}...")
        print(f"  markers: {len(r['markers'])} шт.")
        print(f"  commentaries: {len(r['commentaries'])} шт.")
        print("-" * 60)