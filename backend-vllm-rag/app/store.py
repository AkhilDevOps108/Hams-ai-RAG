from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .schemas import SourceChunk
from .settings import settings
from .text_utils import repair_text

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - optional dependency fallback
    faiss = None


_INDEX_CACHE: dict[str, tuple[float, float, list[dict], np.ndarray]] = {}
_FAISS_CACHE: dict[str, tuple[float, int, object]] = {}


def safe_collection(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name).strip("-")
    return cleaned or "default"


def collection_dir(collection: str) -> Path:
    path = settings.index_dir / safe_collection(collection)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_index(collection: str, chunks: list[dict], embeddings: list[list[float]], *, append: bool = False) -> Path:
    root = collection_dir(collection)
    matrix = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)

    if append and (root / "embeddings.npy").exists() and (root / "chunks.jsonl").exists():
        existing_chunks, existing_matrix = load_index(collection)
        incoming_sources = {str(chunk.get("source", "")) for chunk in chunks}
        kept_pairs = [
            (chunk, existing_matrix[idx])
            for idx, chunk in enumerate(existing_chunks)
            if str(chunk.get("source", "")) not in incoming_sources
        ]
        if kept_pairs:
            existing_chunks = [chunk for chunk, _ in kept_pairs]
            existing_matrix = np.asarray([row for _, row in kept_pairs], dtype=np.float32)
        else:
            existing_chunks = []
            existing_matrix = np.empty((0, matrix.shape[1]), dtype=np.float32)

        next_id = max((int(chunk["id"]) for chunk in existing_chunks), default=-1) + 1
        adjusted_chunks = []
        for idx, chunk in enumerate(chunks):
            adjusted = dict(chunk)
            adjusted["id"] = next_id + idx
            adjusted_chunks.append(adjusted)
        chunks = existing_chunks + adjusted_chunks
        matrix = np.concatenate([existing_matrix, matrix], axis=0)

    np.save(root / "embeddings.npy", matrix)
    save_faiss_index(root, matrix)
    (root / "chunks.jsonl").write_text(
        "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    _INDEX_CACHE.pop(safe_collection(collection), None)
    _FAISS_CACHE.pop(safe_collection(collection), None)
    return root


def save_faiss_index(root: Path, matrix: np.ndarray) -> None:
    if faiss is None or matrix.size == 0:
        return
    dim = int(matrix.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(matrix.astype(np.float32)))
    faiss.write_index(index, str(root / "index.faiss"))


def load_index(collection: str) -> tuple[list[dict], np.ndarray]:
    root = collection_dir(collection)
    emb_path = root / "embeddings.npy"
    chunks_path = root / "chunks.jsonl"
    if not emb_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(f"Collection is not indexed: {collection}")

    cache_key = safe_collection(collection)
    emb_mtime = emb_path.stat().st_mtime
    chunks_mtime = chunks_path.stat().st_mtime
    cached = _INDEX_CACHE.get(cache_key)
    if cached and cached[0] == emb_mtime and cached[1] == chunks_mtime:
        return cached[2], cached[3]

    matrix = np.load(emb_path)
    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for chunk in chunks:
        chunk["text"] = repair_text(str(chunk.get("text", "")))
    _INDEX_CACHE[cache_key] = (emb_mtime, chunks_mtime, chunks, matrix)
    return chunks, matrix


def search(collection: str, query_embedding: list[float], top_k: int) -> list[SourceChunk]:
    chunks, matrix = load_index(collection)
    query = np.asarray(query_embedding, dtype=np.float32)
    query = query / max(float(np.linalg.norm(query)), 1e-12)
    limit = min(max(top_k, 1), len(chunks))
    if limit == 0:
        return []

    ensure_faiss_index(collection, matrix)
    faiss_hits = search_faiss(collection, query, limit, expected_count=len(chunks))
    if faiss_hits is not None:
        return build_results(chunks, faiss_hits)

    scores = matrix @ query
    idxs = np.argpartition(-scores, limit - 1)[:limit]
    idxs = idxs[np.argsort(-scores[idxs])]
    return build_results(chunks, [(int(idx), float(scores[int(idx)])) for idx in idxs])


def ensure_faiss_index(collection: str, matrix: np.ndarray) -> None:
    if faiss is None or matrix.size == 0:
        return
    root = collection_dir(collection)
    index_path = root / "index.faiss"
    if index_path.exists():
        return
    save_faiss_index(root, matrix)


def search_faiss(collection: str, query: np.ndarray, limit: int, *, expected_count: int) -> list[tuple[int, float]] | None:
    if faiss is None:
        return None

    index_path = collection_dir(collection) / "index.faiss"
    if not index_path.exists():
        return None

    mtime = index_path.stat().st_mtime
    cache_key = safe_collection(collection)
    cached = _FAISS_CACHE.get(cache_key)
    if cached and cached[0] == mtime and cached[1] == expected_count:
        index = cached[2]
    else:
        index = faiss.read_index(str(index_path))
        _FAISS_CACHE[cache_key] = (mtime, expected_count, index)
    if int(index.ntotal) != expected_count:
        return None
    distances, indices = index.search(np.ascontiguousarray(query.reshape(1, -1)), limit)
    hits: list[tuple[int, float]] = []
    for idx, score in zip(indices[0], distances[0]):
        if int(idx) < 0:
            continue
        hits.append((int(idx), float(score)))
    return hits


def build_results(chunks: list[dict], scored_indexes: list[tuple[int, float]]) -> list[SourceChunk]:
    results: list[SourceChunk] = []
    for idx, score in scored_indexes:
        chunk = chunks[idx]
        results.append(SourceChunk(
            id=int(chunk["id"]),
            source=str(chunk["source"]),
            page=int(chunk["page"]),
            score=float(score),
            text=str(chunk["text"]),
        ))
    return results


def chunks_by_ids(collection: str, scored_ids: list[tuple[int, float]]) -> list[SourceChunk]:
    chunks, _ = load_index(collection)
    by_id = {int(chunk["id"]): chunk for chunk in chunks}
    results: list[SourceChunk] = []
    for chunk_id, score in scored_ids:
        chunk = by_id.get(int(chunk_id))
        if not chunk:
            continue
        results.append(SourceChunk(
            id=int(chunk["id"]),
            source=str(chunk["source"]),
            page=int(chunk["page"]),
            score=float(score),
            text=str(chunk["text"]),
        ))
    return results
