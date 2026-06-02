from __future__ import annotations

import os
from pathlib import Path


def load_local_env() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_local_env()


class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "vllm")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
    embed_base_url: str = os.getenv("EMBED_BASE_URL", "http://localhost:8001/v1")
    rerank_base_url: str = os.getenv("RERANK_BASE_URL", "http://localhost:8002")

    llm_model: str = os.getenv("LLM_MODEL", "ngen4-ow-4b-thinking")
    embed_model: str = os.getenv("EMBED_MODEL", "Akhil109/bge-m3-enterprise")
    rerank_model: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

    index_dir: Path = Path(os.getenv("INDEX_DIR", "data/indexes"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "12000"))
    request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "120"))


settings = Settings()
