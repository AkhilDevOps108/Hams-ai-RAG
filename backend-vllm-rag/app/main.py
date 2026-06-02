from __future__ import annotations

import re
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import asyncio

from .clients import chat_answer, complete_prompt, embed_texts, rerank, using_mock_services
from .pdf_loader import chunk_pages, extract_pdf_pages, resolve_pdf_path
from .schemas import (
    IngestPdfRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
    SourceChunk,
    QuickSearchRequest,
    QuickSearchResponse,
    InteractiveRequest,
    InteractiveResponse,
    Citation,
)
from . import search_quick
from .settings import settings
from .store import chunks_by_ids, load_index, save_index, search
from .sessions import store as session_store
from .rewriter import rewrite_query
from .text_utils import normalize_search_text


app = FastAPI(title="NGen vLLM RAG Backend", version="0.1.0")
BILINGUAL_QUERY_CACHE: dict[str, str] = {}

# Allow frontend dev origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_base_url": settings.llm_base_url,
        "embed_base_url": settings.embed_base_url,
        "rerank_base_url": settings.rerank_base_url,
    }


@app.post("/v1/ingest/pdf", response_model=IngestResponse)
async def ingest_pdf(req: IngestPdfRequest) -> IngestResponse:
    try:
        pdf_path = resolve_pdf_path(req.path)
        result = await index_pdf_path(
            pdf_path,
            collection=req.collection,
            chunk_chars=req.chunk_chars,
            chunk_overlap=req.chunk_overlap,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result


@app.post("/v1/ingest/upload", response_model=IngestResponse)
async def ingest_uploaded_pdf(
    file: UploadFile = File(...),
    collection: str = Form("default"),
    chunk_chars: int = Form(1600),
    chunk_overlap: int = Form(240),
) -> IngestResponse:
    filename = safe_filename(file.filename or "uploaded.pdf")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported right now.")

    upload_dir = Path("data/uploads") / safe_filename(collection)
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / filename

    try:
        content = await file.read()
        if not content:
            raise ValueError("Uploaded PDF is empty.")
        target.write_bytes(content)
        return await index_pdf_path(
            target,
            collection=collection,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name).strip(".-")
    return cleaned or "uploaded.pdf"


async def index_pdf_path(
    pdf_path: Path,
    *,
    collection: str,
    chunk_chars: int,
    chunk_overlap: int,
) -> IngestResponse:
    pages = extract_pdf_pages(pdf_path)
    chunks = chunk_pages(
        pages,
        source=str(pdf_path),
        chunk_chars=chunk_chars,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("No extractable text chunks found in PDF.")

    embeddings = await embed_texts([chunk["text"] for chunk in chunks], input_type="passage")
    index_path = save_index(collection, chunks, embeddings, append=True)
    try:
        all_chunks, _ = load_index(collection)
        await asyncio.to_thread(search_quick.index_collection, collection, all_chunks)
    except Exception:
        pass
    return IngestResponse(collection=collection, chunks=len(chunks), index_path=str(index_path))


@app.post("/v1/rag/search", response_model=SearchResponse)
async def rag_search(req: SearchRequest) -> SearchResponse:
    chunks = await retrieve(req.collection, req.query, req.top_k, req.rerank_top_k)
    return SearchResponse(chunks=chunks)


@app.post("/v1/search/quick", response_model=QuickSearchResponse)
async def quick_search(req: QuickSearchRequest) -> QuickSearchResponse:
    started = time.perf_counter()
    preprocessing_started = time.perf_counter()
    language = detect_language(req.query)
    preprocessing_ms = elapsed_ms(preprocessing_started)
    search_started = time.perf_counter()
    try:
        results = await asyncio.to_thread(search_quick.search_collection, req.collection, req.query, req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    search_ms = elapsed_ms(search_started)
    return QuickSearchResponse(
        query=req.query,
        language_detected=language,
        results=[format_quick_result(result) for result in results],
        latency_ms={
            "preprocessing": preprocessing_ms,
            "search": search_ms,
            "total": elapsed_ms(started),
        },
    )


@app.post("/v1/rag/query", response_model=QueryResponse)
async def rag_query(req: QueryRequest) -> QueryResponse:
    started = time.perf_counter()
    language = detect_language(req.question)
    retrieval_started = time.perf_counter()
    chunks = await retrieve(req.collection, req.question, req.top_k, req.rerank_top_k)
    retrieval_ms = elapsed_ms(retrieval_started)
    if not chunks:
        answer = fallback_grounded_answer(req.question, chunks, language, error="no retrieved context")
        return QueryResponse(
            query=req.question,
            language_detected=language,
            answer=answer,
            citations=[],
            sources=[],
            latency_ms={
                "retrieval": retrieval_ms,
                "rerank": 0.0,
                "time_to_first_token": 0.0,
                "generation_total": 0.0,
                "total": elapsed_ms(started),
            },
        )
    context, citations_map = build_context(chunks)
    # include citation map in prompt context so model can reference [1],[2]
    citation_lines = "\n".join(f"[{i+1}] => {m['source']} p.{m['page']}" for i, m in enumerate(citations_map))
    full_context = f"Citation map:\n{citation_lines}\n\n{context}"
    generation_started = time.perf_counter()
    try:
        answer = await asyncio.wait_for(
            chat_answer(
                req.question,
                full_context,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ),
            timeout=settings.generation_timeout_seconds,
        )
    except Exception as exc:
        answer = fallback_grounded_answer(req.question, chunks, language, error=str(exc) or repr(exc))
    generation_ms = elapsed_ms(generation_started)
    return QueryResponse(
        query=req.question,
        language_detected=language,
        answer=answer,
        citations=build_citations(chunks),
        sources=chunks,
        latency_ms={
            "retrieval": retrieval_ms,
            "rerank": 0.0,
            "time_to_first_token": generation_ms,
            "generation_total": generation_ms,
            "total": elapsed_ms(started),
        },
    )


async def retrieve(collection: str, query: str, top_k: int, rerank_top_k: int) -> list[SourceChunk]:
    try:
        top_k = max(1, min(top_k, 12))
        rerank_top_k = max(0, min(rerank_top_k, 12))
        pool_size = max(top_k, rerank_top_k, settings.retrieval_pool_size)
        retrieval_query = await expand_retrieval_query(query)
        if using_mock_services():
            quick_hits = await asyncio.to_thread(search_quick.search_collection, collection, retrieval_query, top_k)
            candidates = chunks_by_ids(
                collection,
                [(int(hit["chunk_id"]), float(hit["score"])) for hit in quick_hits],
            )
            if rerank_top_k > 0:
                candidates = candidates[:rerank_top_k]
            return candidates

        try:
            quick_hits = await asyncio.to_thread(search_quick.search_collection, collection, retrieval_query, pool_size)
            keyword_candidates = chunks_by_ids(
                collection,
                [(int(hit["chunk_id"]), float(hit["score"])) for hit in quick_hits],
            )
        except Exception:
            keyword_candidates = []

        dense_candidates = []
        dense_error = ""
        if settings.enable_dense_retrieval:
            try:
                query_embedding = (await embed_texts([retrieval_query], input_type="query"))[0]
                dense_candidates = search(collection, query_embedding, pool_size)
            except Exception as exc:
                dense_error = str(exc) or repr(exc)
                dense_candidates = []

        candidates = merge_hybrid_candidates(dense_candidates, keyword_candidates, limit=pool_size)
        if not candidates and keyword_candidates:
            candidates = keyword_candidates[:pool_size]
        if not candidates and settings.enable_dense_retrieval and dense_error:
            raise ValueError(f"Dense retrieval failed because the embedding service is unavailable: {dense_error}")
        if rerank_top_k > 0 and candidates:
            hybrid_scores = {chunk.id: chunk.score for chunk in candidates}
            try:
                scores = await rerank(retrieval_query, [chunk.text for chunk in candidates])
            except Exception:
                scores = []
            if scores:
                for chunk, score in zip(candidates, scores):
                    chunk.score = blended_relevance_score(hybrid_scores.get(chunk.id, 0.0), float(score))
                candidates.sort(key=lambda chunk: chunk.score, reverse=True)
            candidates = candidates[:rerank_top_k]
        return candidates[:top_k]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def expand_retrieval_query(query: str) -> str:
    normalized = normalize_search_text(query)
    normalized_compact = "".join(normalized.split())
    expansions: list[str] = []
    cross_lingual_terms = [
        (("\u062d\u0642\u0646 \u0627\u0644\u0627\u0648\u0627\u0645\u0631", "\u062d\u0642\u0646\u0627\u0644\u0627\u0648\u0627\u0645\u0631"), "prompt injection command injection prompt attack"),
        (("\u062d\u0642\u0646 \u0627\u0644\u062a\u0639\u0644\u064a\u0645\u0627\u062a", "\u062d\u0642\u0646\u0627\u0644\u062a\u0639\u0644\u064a\u0645\u0627\u062a"), "prompt injection instruction injection"),
        (("\u062d\u0642\u0646 \u0627\u0644\u0645\u0637\u0627\u0644\u0628\u0627\u062a", "\u062d\u0642\u0646\u0627\u0644\u0645\u0637\u0627\u0644\u0628\u0627\u062a"), "prompt injection"),
    ]
    for variants, expansion in cross_lingual_terms:
        if any(term in normalized or term in normalized_compact for term in variants):
            expansions.append(expansion)

    expansions.extend(static_bilingual_expansions(normalized, normalized_compact))

    if settings.enable_llm_query_expansion:
        llm_expansion = await bilingual_query_expansion(query)
        if llm_expansion and llm_expansion.strip() != query.strip():
            expansions.append(llm_expansion.strip())

    unique_expansions = []
    seen = {query.strip().lower()}
    for expansion in expansions:
        key = expansion.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique_expansions.append(expansion.strip())

    if not unique_expansions:
        return query
    return f"{query} {' '.join(unique_expansions)}"


def static_bilingual_expansions(normalized: str, normalized_compact: str) -> list[str]:
    fast_mappings = [
        (("\u062f\u064a \u0628\u064a \u0633\u0643\u0627\u0646", "\u062f\u064a\u0628\u064a\u0633\u0643\u0627\u0646", "dbscan"), "DBSCAN density based clustering headers footers bounding boxes"),
        (("\u0643\u062b\u0627\u0641\u0647", "\u0627\u0644\u0643\u062b\u0627\u0641\u0647"), "density"),
        (("\u0639\u0646\u0642\u062f\u0647", "\u0627\u0644\u062a\u062c\u0645\u064a\u0639", "\u062a\u062c\u0645\u064a\u0639"), "clustering"),
        (("\u0627\u0644\u0645\u0631\u0628\u0639\u0627\u062a", "\u0627\u0644\u0635\u0646\u0627\u062f\u064a\u0642"), "bounding boxes"),
        (("\u0631\u0627\u0633 \u0627\u0644\u0635\u0641\u062d\u0647", "\u062a\u0630\u064a\u064a\u0644", "\u0647\u0627\u0645\u0634"), "header footer"),
    ]
    fast_expansions = []
    for variants, expansion in fast_mappings:
        for term in variants:
            normalized_term = normalize_search_text(term)
            compact_term = "".join(normalized_term.split())
            if normalized_term in normalized or compact_term in normalized_compact:
                fast_expansions.append(expansion)
                break
    mappings = [
        (("دي بي سكان", "ديبيسكان", "dbscan"), "DBSCAN density based clustering headers footers bounding boxes"),
        (("كثافه", "الكثافه"), "density"),
        (("عنقده", "التجميع", "تجميع"), "clustering"),
        (("المربعات", "الصناديق"), "bounding boxes"),
        (("راس الصفحه", "تذييل", "هامش"), "header footer"),
    ]
    expansions: list[str] = fast_expansions
    for variants, expansion in mappings:
        for term in variants:
            normalized_term = normalize_search_text(term)
            compact_term = "".join(normalized_term.split())
            if normalized_term in normalized or compact_term in normalized_compact:
                expansions.append(expansion)
                break
    return expansions


async def bilingual_query_expansion(query: str) -> str:
    cache_key = query.strip()
    if not cache_key:
        return ""
    if cache_key in BILINGUAL_QUERY_CACHE:
        return BILINGUAL_QUERY_CACHE[cache_key]

    if len(cache_key) > 500:
        cache_key = cache_key[:500]

    try:
        prompt = (
            "Create a concise bilingual retrieval query for Arabic-English RAG.\n"
            "Rules:\n"
            "- Keep important named entities and technical terms.\n"
            "- If the input has Arabic, add likely English equivalents.\n"
            "- If the input has English, add likely Arabic equivalents.\n"
            "- Remove conversational filler like 'what is this' or 'explain'.\n"
            "- Return only search keywords/phrases, no explanation.\n\n"
            f"User query: {cache_key}\n"
            "Bilingual retrieval query:"
        )
        expansion = await complete_prompt(
            prompt,
            system="You produce short bilingual search queries for cross-lingual retrieval.",
            temperature=0.0,
            max_tokens=96,
        )
        expansion = " ".join(line.strip(" -") for line in expansion.splitlines() if line.strip())
        expansion = expansion[:300].strip()
    except Exception:
        expansion = ""

    BILINGUAL_QUERY_CACHE[query.strip()] = expansion
    return expansion


def merge_hybrid_candidates(
    dense_candidates: list[SourceChunk],
    keyword_candidates: list[SourceChunk],
    *,
    limit: int,
) -> list[SourceChunk]:
    by_id: dict[int, SourceChunk] = {}
    scores: dict[int, float] = {}
    rrf_k = 60.0

    for rank, chunk in enumerate(dense_candidates, start=1):
        by_id[chunk.id] = chunk
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, chunk in enumerate(keyword_candidates, start=1):
        by_id.setdefault(chunk.id, chunk)
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 2.5 / (rrf_k + rank)

    merged = list(by_id.values())
    for chunk in merged:
        chunk.score = scores.get(chunk.id, chunk.score)
    merged.sort(key=lambda chunk: chunk.score, reverse=True)
    return merged[:limit]


def blended_relevance_score(hybrid_score: float, rerank_score: float) -> float:
    # CPU rerankers can be noisy on extracted Arabic/transliteration text, so keep
    # the hybrid retrieval signal dominant and use rerank as a secondary signal.
    bounded_rerank = max(min(rerank_score, 1.0), -1.0)
    return hybrid_score * (1.0 + 0.05 * bounded_rerank)


def build_context(chunks: list[SourceChunk]) -> str:
    parts: list[str] = []
    remaining = settings.max_context_chars
    mapping: list[dict] = []
    for idx, chunk in enumerate(chunks):
        label = f"[{idx+1}] [{chunk.source} p.{chunk.page}]"
        text = f"{label}\n{chunk.text}\n"
        if len(text) > remaining:
            text = text[:remaining]
        parts.append(text)
        mapping.append({"source": chunk.source, "page": chunk.page, "id": chunk.id})
        remaining -= len(text)
        if remaining <= 0:
            break
    return "\n---\n".join(parts), mapping


@app.post("/v1/rag/interactive", response_model=InteractiveResponse)
async def rag_interactive(req: InteractiveRequest) -> InteractiveResponse:
    started = time.perf_counter()
    session_store.create_session(req.session_id)

    previous_history = session_store.get_history(req.session_id)
    turn = 1 + sum(1 for message in previous_history if message["role"] == "user")
    language = detect_language(req.user_message)

    rewrite_started = time.perf_counter()
    rewritten = await rewrite_query(previous_history, req.user_message)
    rewrite_ms = elapsed_ms(rewrite_started)

    retrieval_started = time.perf_counter()
    chunks = await retrieve(req.collection, rewritten, req.top_k, req.rerank_top_k)
    if not chunks and rewritten != req.user_message:
        chunks = await retrieve(req.collection, req.user_message, req.top_k, req.rerank_top_k)
    retrieval_ms = elapsed_ms(retrieval_started)
    if not chunks:
        answer = fallback_grounded_answer(req.user_message, chunks, language, error="no retrieved context")
        session_store.append_message(req.session_id, "user", req.user_message)
        session_store.append_message(req.session_id, "assistant", answer)
        from .schemas import InteractiveResponse as IR, SessionMessage as SM
        session_history = [SM(role=m["role"], text=m["text"]) for m in session_store.get_history(req.session_id)]
        return IR(
            session_id=req.session_id,
            turn=turn,
            query=req.user_message,
            rewritten_query=rewritten,
            language_detected=language,
            answer=answer,
            citations=[],
            sources=[],
            session_history=session_history,
            latency_ms={
                "query_rewrite": rewrite_ms,
                "retrieval": retrieval_ms,
                "rerank": 0.0,
                "time_to_first_token": 0.0,
                "generation_total": 0.0,
                "total": elapsed_ms(started),
            },
        )

    context, citations_map = build_context(chunks)
    citation_lines = "\n".join(f"[{i+1}] => {m['source']} p.{m['page']}" for i, m in enumerate(citations_map))
    conversation_text = format_history(previous_history[-8:])
    full_context = (
        f"Conversation history before latest turn:\n{conversation_text or 'None'}\n\n"
        f"Original latest user message:\n{req.user_message}\n\n"
        f"Standalone retrieval query:\n{rewritten}\n\n"
        f"Citation map:\n{citation_lines}\n\n"
        f"Retrieved context:\n{context}"
    )

    generation_started = time.perf_counter()
    try:
        answer = await asyncio.wait_for(
            interactive_answer(
                req.user_message,
                rewritten,
                previous_history,
                full_context,
                language=language,
            ),
            timeout=settings.generation_timeout_seconds,
        )
    except Exception as exc:
        answer = fallback_grounded_answer(req.user_message, chunks, language, error=str(exc) or repr(exc))
    generation_ms = elapsed_ms(generation_started)

    session_store.append_message(req.session_id, "user", req.user_message)
    session_store.append_message(req.session_id, "assistant", answer)

    followups = []
    if settings.enable_followup_generation:
        try:
            followup_prompt = (
                "Given the conversation and answer, suggest up to 3 concise follow-up questions. "
                "They should be useful next questions for this same knowledge bank. Return as newline-separated items.\n\n"
                f"Conversation:\n{conversation_text}\n\n"
                f"Latest question:\n{req.user_message}\n\n"
                f"Answer:\n{answer}\n"
            )
            text = await complete_prompt(
                followup_prompt,
                system="Suggest follow-up questions for a user based on the provided answer.",
                temperature=0.7,
                max_tokens=128,
            )
            for line in text.splitlines():
                line = line.strip().lstrip("-0123456789. ")
                if line:
                    followups.append({"question": line})
        except Exception:
            pass

    from .schemas import InteractiveResponse as IR, FollowUpQuestion as FU, SessionMessage as SM

    session_history = [SM(role=m["role"], text=m["text"]) for m in session_store.get_history(req.session_id)]
    fu_objs = [FU(question=f["question"]) for f in followups]
    return IR(
        session_id=req.session_id,
        turn=turn,
        query=req.user_message,
        rewritten_query=rewritten,
        language_detected=language,
        answer=answer,
        citations=build_citations(chunks),
        sources=chunks,
        followups=fu_objs,
        suggested_followups=[item.question for item in fu_objs],
        session_history=session_history,
        latency_ms={
            "query_rewrite": rewrite_ms,
            "retrieval": retrieval_ms,
            "rerank": 0.0,
            "time_to_first_token": generation_ms,
            "generation_total": generation_ms,
            "total": elapsed_ms(started),
        },
    )


@app.delete("/v1/rag/interactive/{session_id}")
def clear_interactive_session(session_id: str) -> dict:
    session_store.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.delete("/v1/rag/interactive/clear_all")
def clear_all_interactive_sessions() -> dict:
    """Clear all interactive session histories from the in-memory store."""
    try:
        session_store.clear_all()
    except Exception:
        # defensive: fallback to iterating existing keys
        for sid in list(session_store._store.keys()):
            session_store.clear_session(sid)
    return {"status": "cleared_all"}


async def interactive_answer(
    question: str,
    rewritten_query: str,
    previous_history: list[dict],
    context: str,
    *,
    language: str,
) -> str:
    system = (
        "You are a conversational RAG assistant. Answer using only the retrieved context and the conversation history. "
        "Resolve follow-up references from the conversation. Keep citations like [1], [2] tied to the citation map. "
        "If the context is insufficient, say what is missing instead of guessing."
    )
    prompt = (
        f"{context}\n\n"
        f"Detected user language: {language}\n"
        f"Latest user question: {question}\n"
        f"Standalone retrieval query: {rewritten_query}\n\n"
        "Use this exact format:\n"
        "Summary:\n"
        "- Direct answer in one short sentence.\n\n"
        "Conversation Context Used:\n"
        "- State how prior turns affected the answer, or write \"None\".\n\n"
        "Key Points:\n"
        "1. First grounded point with citation.\n"
        "2. Second grounded point with citation.\n\n"
        "Missing Or Not Found:\n"
        "- State missing information, or write \"None\".\n"
        "Keep the answer under 90 words.\n"
    )
    return await complete_prompt(prompt, system=system, temperature=0.2, max_tokens=settings.max_generation_tokens)


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{message['role']}: {message['text']}" for message in history)


def detect_language(text: str) -> str:
    arabic_chars = sum(1 for char in text if "\u0600" <= char <= "\u06ff")
    latin_chars = sum(1 for char in text if ("a" <= char.lower() <= "z"))
    if arabic_chars and latin_chars:
        return "mixed"
    if arabic_chars:
        return "ar"
    return "en"


def build_citations(chunks: list[SourceChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        citations.append(Citation(
            id=idx,
            doc_id=doc_identifier(chunk.source),
            chunk_id=chunk_identifier(chunk.source, chunk.id),
            page=chunk.page,
            relevance=chunk.score,
            snippet=chunk.text[:320],
        ))
    return citations


def fallback_grounded_answer(question: str, chunks: list[SourceChunk], language: str, *, error: str) -> str:
    if not chunks:
        if language == "ar":
            return (
                "Summary:\n"
                "- لم يتم العثور على محتوى مطابق في المستندات المتاحة.\n\n"
                "Key Points:\n"
                "1. لم تُرجع عملية الاسترجاع أي مقاطع داعمة لهذا السؤال.\n\n"
                "Missing Or Not Found:\n"
                f"- خدمة التوليد اللغوي غير متاحة حاليا: {error}\n"
            )
        return (
            "Summary:\n"
            "- No matching supporting content was found in the indexed documents.\n\n"
            "Key Points:\n"
            "1. Retrieval did not return grounded chunks for this question.\n\n"
            "Missing Or Not Found:\n"
            f"- The language model service is currently unavailable: {error}\n"
        )

    top_chunks = chunks[:3]
    summary_bits = [chunk.text.strip().replace("\n", " ")[:220] for chunk in top_chunks if chunk.text.strip()]
    summary_text = " ".join(summary_bits)[:500].strip()
    if language == "ar":
        points = "\n".join(
            f"{idx}. مستند مسترجع من الصفحة {chunk.page} في {document_title(chunk.source)} [{idx}]."
            for idx, chunk in enumerate(top_chunks, start=1)
        )
        return (
            "Summary:\n"
            f"- تم العثور على مقاطع ذات صلة، لكن خدمة التوليد غير متاحة حاليا. أقرب محتوى مسترجع: {summary_text}.\n\n"
            "Key Points:\n"
            f"{points}\n\n"
            "Missing Or Not Found:\n"
            f"- تعذر إكمال التوليد من نموذج اللغة حاليا: {error}\n"
        )

    points = "\n".join(
        f"{idx}. Retrieved supporting content from page {chunk.page} in {document_title(chunk.source)} [{idx}]."
        for idx, chunk in enumerate(top_chunks, start=1)
    )
    return (
        "Summary:\n"
        f"- Relevant chunks were retrieved, but the language model service is currently unavailable. Closest grounded content: {summary_text}.\n\n"
        "Key Points:\n"
        f"{points}\n\n"
        "Missing Or Not Found:\n"
        f"- Could not complete final generation because the language model service is unavailable: {error}\n"
    )


def format_quick_result(result: dict) -> dict:
    source = str(result.get("source") or result.get("doc_id") or "")
    chunk_id = int(result.get("chunk_id", 0))
    return {
        "doc_id": doc_identifier(source),
        "chunk_id": chunk_identifier(source, chunk_id),
        "title": document_title(source),
        "snippet": str(result.get("snippet", "")),
        "score": float(result.get("score", 0.0)),
        "source": source,
        "page": int(result.get("page", 0)),
    }


def doc_identifier(source: str) -> str:
    stem = Path(source).stem
    return safe_filename(stem).replace("-", "_") or "document"


def chunk_identifier(source: str, chunk_id: int) -> str:
    return f"{doc_identifier(source)}#{chunk_id}"


def document_title(source: str) -> str:
    return Path(source).stem.replace("_", " ").replace("-", " ").strip() or "Untitled"


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
