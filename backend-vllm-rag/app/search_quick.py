from __future__ import annotations

from pathlib import Path
import shutil
import re
import html
from typing import List

from whoosh import index
from whoosh.fields import Schema, ID, TEXT, NUMERIC
from whoosh.qparser import OrGroup, QueryParser
from whoosh import scoring

from .settings import settings
from .text_utils import normalize_search_text, repair_text
from .store import load_index

TOKEN_PATTERN = r"[A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u06F0-\u06F9]+"
_WHOOSH_CACHE: dict[str, tuple[float, object]] = {}
_TEXT_CACHE: dict[str, tuple[float, list[dict]]] = {}

ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "explain", "for", "from", "has", "have", "here", "how", "i", "in", "is", "it",
    "meaning", "me", "means", "of", "on", "or", "please", "show", "tell", "that", "the",
    "there", "this", "to", "what", "when", "where", "which", "who", "why",
    "with", "word", "you",
}

TRANSLITERATION_STOPWORDS = {
    "ad", "al", "an", "ar", "as", "ash", "at", "el", "l", "ul",
}

ARABIC_STOPWORDS = {
    "ما", "ماذا", "من", "هل", "هو", "هي", "هذا", "هذه", "ذلك", "تلك",
    "في", "عن", "على", "الى", "إلى", "و", "او", "أو", "مع",
}


ARABIC_STOPWORDS = {
    "\u0645\u0627", "\u0645\u0627\u0630\u0627", "\u0645\u0646", "\u0647\u0644",
    "\u0647\u0648", "\u0647\u064A", "\u0647\u0630\u0627", "\u0647\u0630\u0647",
    "\u0630\u0644\u0643", "\u062A\u0644\u0643", "\u0641\u064A", "\u0639\u0646",
    "\u0639\u0644\u0649", "\u0627\u0644\u0649", "\u0648", "\u0627\u0648", "\u0645\u0639",
}


def index_dir_for(collection: str) -> Path:
    root = settings.index_dir / collection
    return root / "whoosh"


def cached_text_chunks(collection: str) -> list[dict]:
    chunks_path = settings.index_dir / collection / "chunks.jsonl"
    mtime = chunks_path.stat().st_mtime if chunks_path.exists() else 0.0
    cached = _TEXT_CACHE.get(collection)
    if cached and cached[0] == mtime:
        return cached[1]

    chunks, _ = load_index(collection)
    prepared = []
    for chunk in chunks:
        text = str(chunk.get("text", ""))
        prepared.append({
            "id": int(chunk.get("id", 0)),
            "source": str(chunk.get("source", "")),
            "page": int(chunk.get("page", 0)),
            "text": text,
            "normalized": normalize_search_text(text.lower()),
        })
    _TEXT_CACHE[collection] = (mtime, prepared)
    return prepared


def clean_query(query: str) -> str:
    query = normalize_search_text(query)
    tokens = re.findall(TOKEN_PATTERN, query.lower(), flags=re.UNICODE)
    meaningful = [
        token
        for token in tokens
        if token not in ENGLISH_STOPWORDS
        and token not in TRANSLITERATION_STOPWORDS
        and token not in ARABIC_STOPWORDS
        and ((has_arabic(token) and len(token) > 1) or (not has_arabic(token) and len(token) > 2))
    ]
    return " ".join(meaningful) or query


def has_arabic(text: str) -> bool:
    return any("\u0600" <= char <= "\u06ff" for char in text)


def arabic_query_variants(query: str) -> list[str]:
    cleaned = clean_query(query)
    tokens = re.findall(TOKEN_PATTERN, cleaned, flags=re.UNICODE)
    variants = [cleaned]
    if tokens:
        variants.append(" ".join(reversed(tokens)))
        variants.append(" ".join(token[::-1] if has_arabic(token) else token for token in tokens))
        variants.append(" ".join(token[::-1] if has_arabic(token) else token for token in reversed(tokens)))
        variants.append("".join(reversed(cleaned)))
        compact = "".join(tokens)
        variants.append(compact)
        variants.append(compact[::-1])
    seen: set[str] = set()
    out: list[str] = []
    for variant in variants:
        normalized = normalize_search_text(variant).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            out.append(normalized)
    return out


def arabic_query_terms(variants: list[str]) -> list[str]:
    terms: set[str] = set()
    for variant in variants:
        for term in re.findall(TOKEN_PATTERN, variant, flags=re.UNICODE):
            if not has_arabic(term):
                continue
            if len(term) < 4:
                continue
            terms.add(term)
            terms.add(term[::-1])
            if term.startswith("\u0627\u0644") and len(term) > 4:
                terms.add(term[2:])
    return sorted(terms, key=len, reverse=True)


def normalized_chars_with_raw_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for index, char in enumerate(text):
        normalized = normalize_search_text(char)
        for normalized_char in normalized:
            chars.append(normalized_char)
            spans.append((index, index + 1))
    return "".join(chars), spans


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    spans = sorted(spans)
    merged = [spans[0]]
    for start, end in spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def render_highlighted_snippet(
    text: str,
    spans: list[tuple[int, int]],
    max_chars: int = 600,
    anchor_start: int | None = None,
) -> str:
    spans = merge_spans(spans)
    if not spans:
        return html.escape(text[:max_chars])

    first_start, first_end = spans[0]
    if anchor_start is not None:
        first_start = anchor_start
    snippet_start = max(0, first_start - 220)
    snippet_end = min(len(text), max(first_end + 360, snippet_start + max_chars))
    active_spans = [
        (max(start, snippet_start) - snippet_start, min(end, snippet_end) - snippet_start)
        for start, end in spans
        if end > snippet_start and start < snippet_end
    ]
    snippet = text[snippet_start:snippet_end]

    parts: list[str] = []
    cursor = 0
    for start, end in merge_spans(active_spans):
        parts.append(html.escape(snippet[cursor:start]))
        parts.append(f"<mark>{html.escape(snippet[start:end])}</mark>")
        cursor = end
    parts.append(html.escape(snippet[cursor:]))

    prefix = "..." if snippet_start > 0 else ""
    suffix = "..." if snippet_end < len(text) else ""
    return prefix + "".join(parts) + suffix


def highlighted_arabic_snippet(text: str, variants: list[str], query_terms: list[str]) -> str:
    normalized, norm_to_raw = normalized_chars_with_raw_spans(text)
    compact_chars: list[str] = []
    compact_to_raw: list[tuple[int, int]] = []
    for char, span in zip(normalized, norm_to_raw):
        if char.isspace():
            continue
        compact_chars.append(char)
        compact_to_raw.append(span)
    compact = "".join(compact_chars)

    raw_spans: list[tuple[int, int]] = []
    for variant in variants:
        variant_compact = re.sub(r"\s+", "", variant)
        if len(variant_compact) < 6:
            continue
        start = compact.find(variant_compact)
        if start >= 0:
            end = start + len(variant_compact)
            raw_spans.append((compact_to_raw[start][0], compact_to_raw[end - 1][1]))
            break

    for term in query_terms:
        if len(term) < 4:
            continue
        start = normalized.find(term)
        if start >= 0:
            end = start + len(term)
            raw_spans.append((norm_to_raw[start][0], norm_to_raw[end - 1][1]))

    return render_highlighted_snippet(text, raw_spans)


def text_query_terms(query: str) -> list[str]:
    cleaned = clean_query(query)
    terms = {
        term
        for term in re.findall(TOKEN_PATTERN, cleaned.lower(), flags=re.UNICODE)
        if len(term) > 2 and not has_arabic(term)
    }
    return sorted(terms, key=len, reverse=True)


def highlighted_text_snippet(text: str, query: str) -> str:
    normalized, norm_to_raw = normalized_chars_with_raw_spans(text.lower())
    raw_spans: list[tuple[int, int]] = []
    anchor_start: int | None = None

    for term in text_query_terms(query):
        start = 0
        while True:
            start = normalized.find(term, start)
            if start < 0:
                break
            end = start + len(term)
            raw_start = norm_to_raw[start][0]
            raw_end = norm_to_raw[end - 1][1]
            raw_spans.append((raw_start, raw_end))
            if anchor_start is None:
                anchor_start = raw_start
            start = end

    return render_highlighted_snippet(text, raw_spans, anchor_start=anchor_start)


def text_match_count(text: str, query: str) -> int:
    normalized = normalize_search_text(text.lower())
    return sum(1 for term in text_query_terms(query) if term in normalized)


def search_text_collection(collection: str, query: str, top_k: int) -> List[dict]:
    terms = text_query_terms(query)
    if not terms:
        return []

    chunks = cached_text_chunks(collection)
    phrase = normalize_search_text(clean_query(query).lower())
    scored: list[tuple[float, dict, list[str]]] = []
    for chunk in chunks:
        normalized = str(chunk["normalized"])
        matched_terms = [term for term in terms if term in normalized]
        if not matched_terms:
            continue
        score = float(len(matched_terms) * 8)
        if len(phrase) >= 6 and phrase in normalized:
            score += 20.0
        score += sum(len(term) for term in matched_terms) / 20.0
        scored.append((score, {
            "doc_id": str(chunk["source"]),
            "chunk_id": int(chunk["id"]),
            "text": str(chunk["text"]),
            "score": score,
            "page": int(chunk["page"]),
            "_matched_terms": len(matched_terms),
        }, matched_terms))

    if not scored:
        return []
    if len(terms) > 1 and any(item["_matched_terms"] > 1 for _, item, _ in scored):
        scored = [(score, item, matched) for score, item, matched in scored if item["_matched_terms"] > 1]
    scored.sort(key=lambda item: item[0], reverse=True)
    results: list[dict] = []
    seen: set[tuple[str, int, str]] = set()
    for _, item, _ in scored:
        text = item.pop("text")
        item["snippet"] = highlighted_text_snippet(text, query)
        key = (
            item["doc_id"],
            item["page"],
            normalize_search_text(item["snippet"])[:160],
        )
        if key in seen:
            continue
        seen.add(key)
        item.pop("_matched_terms", None)
        results.append(item)
        if len(results) >= top_k:
            break
    return results


def search_arabic_collection(collection: str, query: str, top_k: int) -> List[dict]:
    chunks = cached_text_chunks(collection)
    variants = arabic_query_variants(query)
    query_terms = arabic_query_terms(variants)

    scored: list[tuple[float, dict]] = []
    for chunk in chunks:
        text = str(chunk["text"])
        normalized = str(chunk["normalized"])
        compact = re.sub(r"\s+", "", normalized)
        score = 0.0
        matched_terms = 0
        phrase_match = False
        for variant in variants:
            variant_compact = re.sub(r"\s+", "", variant)
            if len(variant) >= 4 and variant in normalized:
                phrase_match = True
                score += 20.0 + len(variant) / 10
            if len(variant_compact) >= 6 and variant_compact in compact:
                phrase_match = True
                score += 35.0 + len(variant_compact) / 10
        for term in query_terms:
            if term in normalized or term in compact:
                matched_terms += 1
                score += 6.0 + len(term) / 10
        if score >= 6.0 and (matched_terms > 0 or score >= 20.0):
            scored.append((score, {
                "doc_id": str(chunk.get("source", "")),
                "chunk_id": int(chunk.get("id", 0)),
                "snippet": highlighted_arabic_snippet(text, variants, query_terms),
                "score": float(score),
                "page": int(chunk.get("page", 0)),
                "_phrase_match": phrase_match,
            }))

    scored.sort(key=lambda item: item[0], reverse=True)
    if any(item["_phrase_match"] for _, item in scored):
        scored = [(score, item) for score, item in scored if item["_phrase_match"]]
    seen: set[tuple[str, int, str]] = set()
    results: list[dict] = []
    for _, item in scored:
        key = (
            item["doc_id"],
            item["page"],
            normalize_search_text(item["snippet"])[:160],
        )
        if key in seen:
            continue
        seen.add(key)
        item.pop("_phrase_match", None)
        results.append(item)
        if len(results) >= top_k:
            break
    return results


def index_collection(collection: str, chunks: list[dict]) -> None:
    """Create/overwrite a Whoosh index for the collection using provided chunks.

    Each chunk is a dict with keys: id, source, page, text
    """
    dirpath = index_dir_for(collection)
    if dirpath.exists():
        shutil.rmtree(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)

    schema = Schema(
        doc_id=ID(stored=True),
        chunk_id=NUMERIC(stored=True),
        page=NUMERIC(stored=True),
        content=TEXT(stored=True),
        content_norm=TEXT(stored=False),
    )

    ix = index.create_in(str(dirpath), schema)

    writer = ix.writer()
    # Rebuild: writer will replace existing docs when committed
    # Add documents
    for chunk in chunks:
        writer.add_document(
            doc_id=str(chunk.get("source", "")),
            chunk_id=int(chunk.get("id", 0)),
            page=int(chunk.get("page", 0)),
            content=repair_text(str(chunk.get("text", ""))),
            content_norm=normalize_search_text(str(chunk.get("text", ""))),
        )
    writer.commit()
    _WHOOSH_CACHE.pop(collection, None)


def open_collection_index(collection: str):
    dirpath = index_dir_for(collection)
    if not dirpath.exists() or not index.exists_in(str(dirpath)):
        raise FileNotFoundError(f"Whoosh index not found for collection: {collection}")

    toc_files = list(dirpath.glob("*.toc"))
    mtime = max((path.stat().st_mtime for path in toc_files), default=dirpath.stat().st_mtime)
    cached = _WHOOSH_CACHE.get(collection)
    if cached and cached[0] == mtime:
        return cached[1]
    ix = index.open_dir(str(dirpath))
    _WHOOSH_CACHE[collection] = (mtime, ix)
    return ix


def search_collection(collection: str, query: str, top_k: int = 10) -> List[dict]:
    if has_arabic(query):
        arabic_results = search_arabic_collection(collection, query, top_k)
        if arabic_results:
            return arabic_results
    else:
        text_results = search_text_collection(collection, query, top_k)
        if text_results:
            return text_results

    ix = open_collection_index(collection)
    search_field = "content_norm" if "content_norm" in ix.schema.names() else "content"
    parser = QueryParser(search_field, schema=ix.schema, group=OrGroup)
    cleaned = clean_query(query)

    results: List[dict] = []
    with ix.searcher(weighting=scoring.BM25F()) as searcher:
        q = parser.parse(cleaned)
        hits = searcher.search(q, limit=max(top_k * 4, top_k))
        if not hits and cleaned != query:
            hits = searcher.search(parser.parse(query), limit=max(top_k * 4, top_k))
        for hit in hits:
            content = hit.get("content") or ""
            matched_terms = text_match_count(content, query)
            if text_query_terms(query) and matched_terms == 0:
                continue
            results.append({
                "doc_id": hit.get("doc_id"),
                "chunk_id": int(hit.get("chunk_id", 0)),
                "snippet": highlighted_text_snippet(content, query),
                "score": float(hit.score + matched_terms * 3),
                "page": int(hit.get("page", 0)),
                "_matched_terms": matched_terms,
            })
    if results and max(item["_matched_terms"] for item in results) > 1:
        results = [item for item in results if item["_matched_terms"] > 1]
    results.sort(key=lambda item: item["score"], reverse=True)
    for item in results:
        item.pop("_matched_terms", None)
    return results[:top_k]
