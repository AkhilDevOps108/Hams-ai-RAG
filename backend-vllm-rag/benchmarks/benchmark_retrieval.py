"""Simple retrieval benchmark for the RAG search endpoint.

Usage: python benchmark_retrieval.py --url http://localhost:8080/v1/rag/search --queries queries.txt --iterations 20
"""
import argparse
import time
import httpx


def load_queries(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080/v1/rag/search")
    parser.add_argument("--queries", default=None)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()

    queries = ["What are the assessment requirements?", "Summarize the document."]
    if args.queries:
        queries = load_queries(args.queries)

    timings = []
    for i in range(args.iterations):
        q = queries[i % len(queries)]
        payload = {"collection": "hamsai", "query": q, "top_k": 8, "rerank_top_k": 4}
        t0 = time.perf_counter()
        resp = httpx.post(args.url, json=payload, timeout=120)
        t1 = time.perf_counter()
        resp.raise_for_status()
        timings.append(t1 - t0)
        print(f"Iter {i+1}/{args.iterations}: {timings[-1]:.3f}s")

    print(f"avg: {sum(timings)/len(timings):.3f}s, min: {min(timings):.3f}s, max: {max(timings):.3f}s")


if __name__ == "__main__":
    main()
