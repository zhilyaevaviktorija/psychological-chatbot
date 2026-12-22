"""
Системный промпт и сборка пользовательского промпта
"""
SYSTEM_PROMPT = """Ты — ассистент психолога и анализируешь динамику клиента в психотерапии.
Напиши 2-3 предложения: что изменилось в состоянии клиента.
Используй только данные из контекста. Не выдумывай.
Упомяни session_id, на которые опираешься.
"""

def build_user_prompt(guardrail_result: dict, tool_outputs: dict) -> str:
    """Собирает короткий промпт для LLM"""
    parts = [
        f"Отзыв клиента: {guardrail_result['raw_text']}",
        f"Тема: {guardrail_result['topic']} | Риск: {guardrail_result['risk_level']}",
    ]
    if "rag" in tool_outputs and tool_outputs["rag"]:
        rag_lines = []
        for r in tool_outputs["rag"][:2]:
            top_markers = sorted(
                r.get("markers", []),
                key=lambda m: m.get("weight", 0),
                reverse=True,
            )[:2]
            marker_str = ", ".join(
                f"{m.get('markup_im', '?')}(w={m.get('weight', 0):.2f})"
                for m in top_markers
            )
            rag_lines.append(
                f"  session {r['session_id']} (score={r['score']:.2f}): "
                f"{r['text'][:120]} | маркеры: {marker_str}"
            )
        parts.append("Похожие записи:\n" + "\n".join(rag_lines))
    if "recent" in tool_outputs and tool_outputs["recent"]:
        recent_lines = [
            f"  session {fb['session_id']}: {fb['text'][:100]}..."
            for fb in tool_outputs["recent"][-2:]
        ]
        parts.append("Последние записи:\n" + "\n".join(recent_lines))
    return "\n\n".join(parts)