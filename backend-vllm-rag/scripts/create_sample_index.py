"""Create a small sample collection index and Whoosh index for local testing.

This script creates a collection named 'hamsai' with a few chunks and
dummy embeddings so you can test `/v1/search/quick` and retrieval locally
without running the embedding service.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import json

from app.store import save_index
from app import search_quick


def main():
    collection = "hamsai"
    chunks = [
        {"id": 0, "source": "sample.pdf", "page": 1, "text": "This assessment requires creating a RAG backend and tests."},
        {"id": 1, "source": "sample.pdf", "page": 2, "text": "Ensure Docker, vLLM services, and embeddings are configured."},
        {"id": 2, "source": "sample.pdf", "page": 3, "text": "Provide a quick search (BM25) and smart RAG endpoints."},
    ]

    # Create dummy embeddings (3 x 8)
    embeddings = [np.random.rand(8).tolist() for _ in chunks]

    # Save numpy index and chunks
    root = save_index(collection, chunks, embeddings)
    print(f"Saved index to {root}")

    # Build Whoosh index
    search_quick.index_collection(collection, chunks)
    print("Whoosh index created for collection", collection)


if __name__ == "__main__":
    main()
