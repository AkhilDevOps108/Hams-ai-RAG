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
    tnsa_base_url: str = os.getenv("TNSA_BASE_URL", "https://api.tnsaai.com")
    tnsa_api_key: str = os.getenv("TNSA_API_KEY", "")
    embed_base_url: str = os.getenv("EMBED_BASE_URL", "http://localhost:8001/v1")
    rerank_base_url: str = os.getenv("RERANK_BASE_URL", "http://localhost:8002")

    llm_model: str = os.getenv("LLM_MODEL", "ngen4-ow-4b-thinking")
    embed_model: str = os.getenv("EMBED_MODEL", "Akhil109/bge-m3-enterprise")
    rerank_model: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

    index_dir: Path = Path(os.getenv("INDEX_DIR", "data/indexes"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "1800"))
    request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "90"))
    max_generation_tokens: int = int(os.getenv("MAX_GENERATION_TOKENS", "180"))
    generation_timeout_seconds: float = float(os.getenv("GENERATION_TIMEOUT_SECONDS", "60"))
    retrieval_pool_size: int = int(os.getenv("RETRIEVAL_POOL_SIZE", "8"))
    enable_dense_retrieval: bool = os.getenv("ENABLE_DENSE_RETRIEVAL", "1") == "1"
    enable_llm_query_expansion: bool = os.getenv("ENABLE_LLM_QUERY_EXPANSION", "0") == "1"
    enable_llm_rewrite: bool = os.getenv("ENABLE_LLM_REWRITE", "0") == "1"
    enable_followup_generation: bool = os.getenv("ENABLE_FOLLOWUP_GENERATION", "0") == "1"


settings = Settings()
