from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def post_json(url: str, payload: dict, timeout: int) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def case_passed(case: dict, chunks: list[dict], top_n: int) -> tuple[bool, int | None]:
    source_need = case.get("expected_source_contains", "").lower()
    text_need = case.get("expected_text_contains", "").lower()
    for rank, chunk in enumerate(chunks[:top_n], start=1):
        source = str(chunk.get("source", "")).lower()
        text = str(chunk.get("text", "")).lower()
        source_ok = not source_need or source_need in source
        text_ok = not text_need or text_need in text
        if source_ok and text_ok:
            return True, rank
    return False, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Arabic-English cross-lingual retrieval.")
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--collection", default="hamsai")
    parser.add_argument("--cases", default="benchmarks/crosslingual_cases.json")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--rerank-top-k", type=int, default=8)
    parser.add_argument("--pass-at", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    cases_path = Path(args.cases)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    passed = 0
    reciprocal_ranks = []
    rows = []
    for case in cases:
        started = time.perf_counter()
        payload = {
            "collection": args.collection,
            "query": case["query"],
            "top_k": args.top_k,
            "rerank_top_k": args.rerank_top_k,
        }
        body = post_json(f"{args.api.rstrip('/')}/v1/rag/search", payload, args.timeout)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        chunks = body.get("chunks", [])
        ok, rank = case_passed(case, chunks, args.pass_at)
        passed += int(ok)
        reciprocal_ranks.append(0.0 if rank is None else 1.0 / rank)
        top = chunks[0] if chunks else {}
        rows.append({
            "id": case["id"],
            "direction": case["direction"],
            "pass": ok,
            "rank": rank,
            "latency_ms": elapsed_ms,
            "top_chunk": top.get("id"),
            "top_page": top.get("page"),
            "top_source": top.get("source"),
        })

    total = len(cases)
    recall = passed / total if total else 0.0
    mrr = sum(reciprocal_ranks) / total if total else 0.0

    print(json.dumps({
        "collection": args.collection,
        "cases": total,
        f"recall_at_{args.pass_at}": round(recall, 4),
        "mrr": round(mrr, 4),
        "results": rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
