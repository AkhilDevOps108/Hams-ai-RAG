from __future__ import annotations

import json
import httpx

from .settings import settings
import os
import hashlib
import numpy as np

# Mock services toggle (set MOCK_SERVICES=1 in .env to enable)
USE_MOCK = os.getenv("MOCK_SERVICES", "0") == "1"


def using_tnsa() -> bool:
    return settings.llm_provider.lower() == "tnsa"


def using_mock_services() -> bool:
    return USE_MOCK


def extract_tnsa_text(body: object) -> str:
    if isinstance(body, str):
        return body
    if not isinstance(body, dict):
        raise ValueError(f"Unsupported TNSA response type: {type(body).__name__}")
    for key in ("text", "response", "answer", "output", "completion"):
        value = body.get(key)
        if isinstance(value, str):
            return value
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict):
            message = choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
            for key in ("text", "content"):
                value = choice.get(key)
                if isinstance(value, str):
                    return value
    data = body.get("data")
    if isinstance(data, dict):
        return extract_tnsa_text(data)
    raise ValueError(f"Could not find generated text in TNSA response keys: {sorted(body.keys())}")


def extract_tnsa_sse_text(raw: str) -> str:
    pieces: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            pieces.append(payload)
            continue
        if not isinstance(event, dict):
            continue
        # Skip reasoning-only tokens; keep answer deltas.
        for key in ("answer", "response", "text", "content", "token", "delta", "output"):
            value = event.get(key)
            if isinstance(value, str):
                pieces.append(value)
                break
    text = "".join(pieces).strip()
    if not text:
        raise ValueError("TNSA response contained no answer text.")
    return text


async def complete_prompt(
    prompt: str,
    *,
    system: str | None = None,
    temperature: float,
    max_tokens: int,
    history: list[dict] | None = None,
    chat_id: str | None = None,
) -> str:
    max_tokens = min(max_tokens, settings.max_generation_tokens)
    messages = [{"role": "system", "content": system or "You are a helpful assistant."}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    if using_tnsa():
        if not settings.tnsa_api_key:
            raise ValueError("TNSA_API_KEY is required when LLM_PROVIDER=tnsa.")
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        payload = {
            "model": settings.llm_model,
            "prompt": full_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if history:
            payload["history"] = history
        if chat_id:
            payload["chat_id"] = chat_id
        headers = {
            "x-api-key": settings.tnsa_api_key,
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(
            timeout=settings.request_timeout,
            connect=min(8.0, settings.request_timeout),
            read=settings.request_timeout,
            write=min(15.0, settings.request_timeout),
        )
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{settings.tnsa_base_url.rstrip('/')}/infer", headers=headers, json=payload)
            resp.raise_for_status()
        try:
            return extract_tnsa_text(resp.json())
        except ValueError:
            return extract_tnsa_sse_text(resp.text)

    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if chat_id:
        payload["user"] = chat_id
    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        resp = await client.post(f"{settings.llm_base_url}/chat/completions", json=payload)
        resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _prepare_embedding_inputs(texts: list[str], input_type: str) -> list[str]:
    if not settings.embed_model.lower().endswith("e5-small") and "e5" not in settings.embed_model.lower():
        return texts

    prefix = "query: " if input_type == "query" else "passage: "
    prepared = []
    for text in texts:
        stripped = text.strip()
        if stripped.startswith(("query:", "passage:")):
            prepared.append(stripped)
        else:
            prepared.append(prefix + stripped)
    return prepared


async def embed_texts(texts: list[str], *, input_type: str = "passage") -> list[list[float]]:
    if USE_MOCK:
        # deterministic pseudo-embeddings using hash -> vector
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            # create a small vector from hash bytes
            vec = np.frombuffer(h[:32], dtype=np.uint8).astype(np.float32)
            vec = vec / (np.linalg.norm(vec) + 1e-12)
            out.append(vec.tolist())
        return out

    prepared_texts = _prepare_embedding_inputs(texts, input_type)
    payload = {"model": settings.embed_model, "input": prepared_texts}
    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        base_url = settings.embed_base_url.rstrip("/")
        openai_urls = [f"{base_url}/embeddings"]
        if not base_url.endswith("/v1"):
            openai_urls.append(f"{base_url}/v1/embeddings")
        last_error: Exception | None = None
        for url in openai_urls:
            try:
                resp = await client.post(url, json=payload)
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()
                data = resp.json()["data"]
                data = sorted(data, key=lambda item: item["index"])
                return [item["embedding"] for item in data]
            except httpx.HTTPError as exc:
                last_error = exc
                if not isinstance(exc, httpx.HTTPStatusError):
                    break

        embeddings = []
        simple_urls = [f"{base_url}/embed"]
        if base_url.endswith("/v1"):
            simple_urls.append(f"{base_url[:-3]}/embed")
        for url in simple_urls:
            try:
                embeddings = []
                for text in prepared_texts:
                    resp = await client.post(url, json={"text": text})
                    if resp.status_code == 404:
                        raise httpx.HTTPStatusError("not found", request=resp.request, response=resp)
                    resp.raise_for_status()
                    body = resp.json()
                    embeddings.append(body["embedding"])
                return embeddings
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code != 404:
                    raise
        if last_error:
            raise last_error
        raise ValueError(f"No embedding endpoint found under {base_url}")


async def rerank(query: str, documents: list[str]) -> list[float]:
    if not documents:
        return []

    if USE_MOCK:
        # simple overlap-based scoring
        q_tokens = set(w.lower() for w in query.split())
        scores = []
        for doc in documents:
            d_tokens = set(w.lower().strip('.,') for w in doc.split())
            overlap = len(q_tokens & d_tokens)
            scores.append(float(overlap))
        # normalize
        maxv = max(scores) if scores else 1.0
        if maxv > 0:
            scores = [s / maxv for s in scores]
        return scores

    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": documents,
    }
    timeout = httpx.Timeout(
        timeout=min(8.0, settings.request_timeout),
        connect=min(3.0, settings.request_timeout),
        read=min(8.0, settings.request_timeout),
        write=min(5.0, settings.request_timeout),
    )
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{settings.rerank_base_url}/rerank", json=payload)
        if resp.status_code == 404:
            return await score_pairs(query, documents)
        resp.raise_for_status()

    body = resp.json()
    scores = [0.0] * len(documents)
    for item in body.get("results", []):
        idx = item.get("index")
        score = item.get("relevance_score", item.get("score", 0.0))
        if isinstance(idx, int) and 0 <= idx < len(scores):
            scores[idx] = float(score)
    return scores


async def score_pairs(query: str, documents: list[str]) -> list[float]:
    payload = {
        "model": settings.rerank_model,
        "text_1": [query] * len(documents),
        "text_2": documents,
    }
    timeout = httpx.Timeout(
        timeout=min(8.0, settings.request_timeout),
        connect=min(3.0, settings.request_timeout),
        read=min(8.0, settings.request_timeout),
        write=min(5.0, settings.request_timeout),
    )
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{settings.rerank_base_url}/score", json=payload)
        resp.raise_for_status()

    body = resp.json()
    if isinstance(body, list):
        return [float(item.get("score", item)) if isinstance(item, dict) else float(item) for item in body]
    data = body.get("data", [])
    return [float(item.get("score", item)) if isinstance(item, dict) else float(item) for item in data]


async def chat_answer(question: str, context: str, *, temperature: float, max_tokens: int) -> str:
    system = (
        "You are NGen-4-OW-4B-Thinking, a precise RAG assistant. "
        "Answer using the provided context. If the context is insufficient, say what is missing. "
        "When using facts from the context, append numeric citations like [1], [2], etc., matching the provided citation map. "
        "Write in a clean, structured format that is easy to scan."
    )
    user = (
        "Context:\n"
        f"{context}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Use this exact format:\n"
        "Summary:\n"
        "- One short sentence that directly answers the question.\n\n"
        "Key Points:\n"
        "1. First important point with citation.\n"
        "2. Second important point with citation.\n"
        "Missing Or Not Found:\n"
        "- State only what is missing from the retrieved context, or write \"None\".\n\n"
        "Keep the answer under 90 words. Do not use markdown tables. Include citation markers like [1] tied to the context chunks."
    )
    if USE_MOCK:
        # Very small template-based response using context and question
        # Attempt to extract citation labels from context
        lines = [l.strip() for l in context.splitlines() if l.strip()]
        citations = [l for l in lines if l.startswith("[1]") or l.startswith("[2]") or l.startswith("[3]")]
        summary = None
        # find first chunk content after a citation marker
        for i, line in enumerate(lines):
            if line.startswith("[1]"):
                # take next non-empty lines as summary
                summary = " ".join(lines[i:i+2])
                break
        if not summary:
            summary = f"Mock answer for: {question}"
        ans = f"{summary}\n\nSources: {', '.join(f'[{i+1}]' for i in range(len(citations)))}"
        return ans

    return await complete_prompt(
        user,
        system=system,
        temperature=temperature,
        max_tokens=max_tokens,
    )
