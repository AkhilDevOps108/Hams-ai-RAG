from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .schemas import SourceChunk
from .settings import settings
from .text_utils import repair_text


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
    (root / "chunks.jsonl").write_text(
        "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return root


def load_index(collection: str) -> tuple[list[dict], np.ndarray]:
    root = collection_dir(collection)
    emb_path = root / "embeddings.npy"
    chunks_path = root / "chunks.jsonl"
    if not emb_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(f"Collection is not indexed: {collection}")

    matrix = np.load(emb_path)
    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for chunk in chunks:
        chunk["text"] = repair_text(str(chunk.get("text", "")))
    return chunks, matrix


def search(collection: str, query_embedding: list[float], top_k: int) -> list[SourceChunk]:
    chunks, matrix = load_index(collection)
    query = np.asarray(query_embedding, dtype=np.float32)
    query = query / max(float(np.linalg.norm(query)), 1e-12)
    scores = matrix @ query
    limit = min(max(top_k, 1), len(chunks))
    idxs = np.argpartition(-scores, limit - 1)[:limit]
    idxs = idxs[np.argsort(-scores[idxs])]

    results: list[SourceChunk] = []
    for idx in idxs:
        chunk = chunks[int(idx)]
        results.append(SourceChunk(
            id=int(chunk["id"]),
            source=str(chunk["source"]),
            page=int(chunk["page"]),
            score=float(scores[int(idx)]),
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
