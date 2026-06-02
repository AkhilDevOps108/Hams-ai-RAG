"""Run concurrent requests against the RAG query endpoint to measure throughput.

Usage: python benchmark_concurrency.py --url http://localhost:8080/v1/rag/query --concurrency 20 --requests 100
"""
import argparse
import asyncio
import time
import httpx


async def worker(client: httpx.AsyncClient, url: str, payload: dict, results: list):
    t0 = time.perf_counter()
    resp = await client.post(url, json=payload, timeout=120)
    t1 = time.perf_counter()
    resp.raise_for_status()
    results.append(t1 - t0)


async def run(url: str, concurrency: int, total: int):
    payload = {"collection": "hamsai", "question": "Summarize the assessment.", "top_k": 5, "rerank_top_k": 3, "temperature": 0.2, "max_tokens": 200}
    results = []
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as client:
        async def sem_worker():
            async with sem:
                await worker(client, url, payload, results)

        tasks = [asyncio.create_task(sem_worker()) for _ in range(total)]
        t0 = time.perf_counter()
        await asyncio.gather(*tasks)
        t1 = time.perf_counter()

    print(f"Completed {len(results)} requests in {t1-t0:.3f}s")
    if results:
        print(f"avg: {sum(results)/len(results):.3f}s, min: {min(results):.3f}s, max: {max(results):.3f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080/v1/rag/query")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests", type=int, default=50)
    args = parser.parse_args()
    asyncio.run(run(args.url, args.concurrency, args.requests))


if __name__ == "__main__":
    main()
