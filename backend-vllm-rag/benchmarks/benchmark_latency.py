"""Measure single-request latency to several endpoints and report results."""
import argparse
import time
import httpx


def measure(url: str, payload: dict, timeout: int = 60):
    t0 = time.perf_counter()
    resp = httpx.post(url, json=payload, timeout=timeout)
    t1 = time.perf_counter()
    resp.raise_for_status()
    return t1 - t0, resp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://localhost:8080")
    args = parser.parse_args()

    search_url = args.host + "/v1/rag/search"
    query_url = args.host + "/v1/rag/query"
    quick_url = args.host + "/v1/search/quick"

    print("Measuring retrieval...")
    t, _ = measure(search_url, {"collection": "hamsai", "query": "overview", "top_k": 5, "rerank_top_k": 3})
    print(f"Retrieval: {t:.3f}s")

    print("Measuring generation...")
    t, _ = measure(query_url, {"collection": "hamsai", "question": "Summarize the assessment.", "top_k": 5, "rerank_top_k": 3, "temperature": 0.2, "max_tokens": 200}, timeout=120)
    print(f"Generation: {t:.3f}s")

    print("Measuring quick search (BM25)...")
    t, _ = measure(quick_url, {"collection": "hamsai", "query": "assessment", "top_k": 5})
    print(f"Quick search: {t:.3f}s")


if __name__ == "__main__":
    main()
