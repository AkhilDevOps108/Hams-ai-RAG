from __future__ import annotations

import re

from .clients import complete_prompt
from .settings import settings


async def rewrite_query(session_history: list[dict], question: str) -> str:
    """Use the LLM service to rewrite a user question into a standalone query
    that includes conversational context. Falls back to the original question
    on failure.
    """
    if not session_history:
        return question

    if not settings.enable_llm_rewrite:
        return local_rewrite(session_history, question)

    try:
        system = (
            "You rewrite conversational follow-up questions into standalone retrieval queries. "
            "Use the prior conversation only to resolve references like 'that', 'those', 'it', "
            "'the first one', or language switches. Return only one concise standalone search query. "
            "Do not answer the question."
        )
        history_text = "\n".join(f"{m['role']}: {m['text']}" for m in session_history[-6:])
        user = (
            f"Conversation history:\n{history_text}\n\n"
            f"Latest user question:\n{question}\n\n"
            "Standalone retrieval query:"
        )
        return (await complete_prompt(user, system=system, temperature=0.0, max_tokens=128)).strip()
    except Exception:
        return local_rewrite(session_history, question)


def local_rewrite(session_history: list[dict], question: str) -> str:
    """Fast heuristic rewrite for the latency-critical interactive path."""
    text = question.strip()
    if not text:
        return question
    if len(text.split()) >= 4 and not re.search(r"\b(it|its|that|those|this|first|second|third)\b", text, re.I):
        return text

    anchors: list[str] = []
    for message in reversed(session_history[-6:]):
        if message.get("role") != "user":
            continue
        candidate = str(message.get("text", "")).strip()
        if candidate:
            anchors.append(candidate)
        if len(anchors) >= 2:
            break
    if not anchors:
        return text
    return f"{text} {' '.join(reversed(anchors))}"[:300]
