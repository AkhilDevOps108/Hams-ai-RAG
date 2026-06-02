"""Benchmark LLM generation via the RAG Query endpoint.

Usage: python benchmark_generation.py --url http://localhost:8080/v1/rag/query --iterations 20
"""
import argparse
import time
import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080/v1/rag/query")
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()

    question = "Summarize the assessment requirements."
    timings = []
    for i in range(args.iterations):
        payload = {"collection": "hamsai", "question": question, "top_k": 8, "rerank_top_k": 4, "temperature": 0.2, "max_tokens": 400}
        t0 = time.perf_counter()
        resp = httpx.post(args.url, json=payload, timeout=180)
        t1 = time.perf_counter()
        resp.raise_for_status()
        timings.append(t1 - t0)
        print(f"Iter {i+1}/{args.iterations}: {timings[-1]:.3f}s")

    print(f"avg: {sum(timings)/len(timings):.3f}s, min: {min(timings):.3f}s, max: {max(timings):.3f}s")


if __name__ == "__main__":
    main()
