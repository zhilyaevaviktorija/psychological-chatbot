"""
Группировка размеченных языковых единиц (275 строк) по сессиям (text_id)
На вход: CSV с колонками text_id, text_category, unit_of_dynamic, context,
         markup_IM, APES_mark, commentary_audio_s1, weight_base
На выход: JSONL с 14 дневниковыми записями для RAG
"""

import pandas as pd
import json
from pathlib import Path


def load_and_group_feedback(
    csv_path: str = "data/raw/client_diary.csv",
    output_path: str = "data/processed/feedback.jsonl",
    sep: str = ",",
    encoding: str = "utf-8-sig",
) -> list[dict]:
    df = pd.read_csv(csv_path, sep=sep, encoding=encoding)
    df.columns = df.columns.str.strip()

    feedbacks = []
    for text_id, group in df.groupby("text_id"):
        # 1. Убираем дубликаты фрагментов context (текст клиента) перед склейкой
        texts = group["context"].dropna().drop_duplicates().tolist()
        full_text = " ".join(str(t) for t in texts)

        # 2. Категории текста
        categories = group["text_category"].dropna().unique().tolist()

        # 3. Комментарии психолога
        commentaries = [
            str(c) for c in group["commentary_audio_s1"].tolist()
            if pd.notna(c)
        ]

        # 4. Маркеры динамики с весами
        markers = []
        for _, row in group.iterrows():
            marker = {
                "unit": row.get("unit_of_dynamic"),
                "markup_im": row.get("markup_IM"),
                "apes": row.get("APES_mark"),
                "category": row.get("text_category"),
                "weight": float(row.get("weight_base", 0.0)),  # гарантируем float
                "has_commentary": bool(pd.notna(row.get("commentary_audio_s1"))),
            }
            # Убираем NaN, но оставляем weight и has_commentary
            marker = {
                k: v for k, v in marker.items()
                if k in ["has_commentary", "weight"] or pd.notna(v)
            }
            if marker:
                markers.append(marker)

        feedbacks.append({
            "session_id": str(int(text_id)) if pd.notna(text_id) else str(text_id),
            "text": full_text,
            "categories": categories,
            "commentaries": commentaries,
            "markers": markers,
            "n_fragments": len(texts),
            "n_markers": len(markers),
            "n_with_commentary": sum(1 for m in markers if m.get("has_commentary")),
        })

    Path(output_path).parent.mkdir(exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in feedbacks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_markers = sum(r["n_markers"] for r in feedbacks)
    total_with_commentary = sum(r["n_with_commentary"] for r in feedbacks)
    print(f"Сгруппировано {len(feedbacks)} записей из {len(df)} строк")
    print(f"Всего маркеров: {total_markers} (из них с комментарием: {total_with_commentary})")
    print(f"Сохранено в {output_path}")
    return feedbacks


if __name__ == "__main__":
    load_and_group_feedback()